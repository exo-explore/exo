"""Kimi K3 / K3.1 XTML chat encoding helpers.

Adapted from Moonshot / ``it-academy/Kimi-K3.1-Pro-MLX`` (``encoding_k3.py``, MIT license).
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, cast

OPEN_TOKEN = "<|open|>"
CLOSE_TOKEN = "<|close|>"
SEP_TOKEN = "<|sep|>"
END_OF_MSG_TOKEN = "<|end_of_msg|>"
IMAGE_PLACEHOLDER = "<|kimi_image_placeholder|>"

VALID_THINKING_EFFORTS = frozenset({"low", "high", "max"})

# (key, XTML type, rendered text): non-strings preserve their JSON literal text,
# strings are decoded text.
XtmlArgument = tuple[str, str, str]


@dataclass(frozen=True)
class EncodeSegment:
    text: str
    allow_special: bool = False


class _ImagePromptState:
    def __init__(self, image_prompts: list[str] | None = None) -> None:
        self.image_prompts = image_prompts
        self.index = 0

    def next_prompt(self) -> str:
        if self.image_prompts is None:
            return IMAGE_PLACEHOLDER
        if self.index >= len(self.image_prompts):
            raise ValueError("More image placeholders than image prompts.")
        prompt = self.image_prompts[self.index]
        self.index += 1
        return prompt

    def assert_consumed(self) -> None:
        if self.image_prompts is None:
            return
        if self.index != len(self.image_prompts):
            raise ValueError(
                f"image prompt count {len(self.image_prompts)} != "
                f"consumed placeholder count {self.index}"
            )


def _segment(text: object, *, allow_special: bool = False) -> list[EncodeSegment]:
    s = str(text)
    if not s:
        return []
    return [EncodeSegment(s, allow_special=allow_special)]


def _control(text: str) -> list[EncodeSegment]:
    return _segment(text, allow_special=True)


def _text(text: object) -> list[EncodeSegment]:
    return _segment(text, allow_special=False)


def _append_text(
    segments: list[EncodeSegment],
    text: object,
    image_state: _ImagePromptState,
) -> None:
    s = str(text)
    if s == "":
        return
    if image_state.image_prompts is None or IMAGE_PLACEHOLDER not in s:
        segments.extend(_text(s))
        return

    parts = s.split(IMAGE_PLACEHOLDER)
    for i, part in enumerate(parts):
        segments.extend(_text(part))
        if i < len(parts) - 1:
            segments.extend(_segment(image_state.next_prompt(), allow_special=True))


def _escape_attr_value(value: object) -> str:
    return str(value).replace("&", "&amp;").replace('"', "&quot;")


def _attr(key: str, value: object) -> list[EncodeSegment]:
    return (
        _text(f" {key}")
        + _text('="')
        + _text(_escape_attr_value(value))
        + _text('"')
    )


def _open_tag(
    tag: str, attrs: Iterable[tuple[str, object]] = ()
) -> list[EncodeSegment]:
    segments: list[EncodeSegment] = []
    segments.extend(_control(OPEN_TOKEN))
    segments.extend(_text(tag))
    for key, value in attrs:
        segments.extend(_attr(key, value))
    segments.extend(_control(SEP_TOKEN))
    return segments


def _close_tag(tag: str) -> list[EncodeSegment]:
    segments: list[EncodeSegment] = []
    segments.extend(_control(CLOSE_TOKEN))
    segments.extend(_text(tag))
    segments.extend(_control(SEP_TOKEN))
    return segments


def _end_of_msg() -> list[EncodeSegment]:
    return _control(END_OF_MSG_TOKEN)


def _json_compact(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _xtml_type(value: object) -> str:
    if isinstance(value, bool):
        return "boolean"
    if value is None:
        return "null"
    if isinstance(value, (int, float)):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, dict):
        return "object"
    return "array"


def _xtml_value(value: object) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False)


def _get_value(obj: object, key: str, default: object = None) -> object:
    if isinstance(obj, dict):
        return cast(dict[str, object], obj).get(key, default)
    return getattr(obj, key, default)


def extract_response_schema(response_format: object) -> object:
    if response_format is None:
        return None
    json_schema = _get_value(response_format, "json_schema")
    if json_schema is None:
        return None
    if isinstance(json_schema, dict):
        js = cast(dict[str, object], json_schema)
        return js.get("schema", js.get("json_schema", js))
    schema = _get_value(json_schema, "schema")
    if schema is not None:
        return schema
    schema = _get_value(json_schema, "json_schema")
    if schema is not None:
        return schema
    return json_schema


def deep_sort_dict(obj: Any) -> Any:  # pyright: ignore[reportAny]
    if isinstance(obj, dict):
        d = cast(dict[str, Any], obj)
        return {k: deep_sort_dict(v) for k, v in sorted(d.items())}
    if isinstance(obj, list):
        items = cast(list[Any], obj)
        return [deep_sort_dict(item) for item in items]
    return obj  # pyright: ignore[reportAny]


def _parse_arguments_object(s: str) -> list[XtmlArgument]:
    """Parse a JSON object string one level deep without re-serializing nested values."""
    idx = 0

    def _skip_whitespaces() -> None:
        nonlocal idx
        while idx < len(s) and s[idx] in (" ", "\t", "\n", "\r"):
            idx += 1

    def _next_char() -> str | None:
        nonlocal idx
        if idx < len(s):
            c = s[idx]
            idx += 1
            return c
        return None

    _skip_whitespaces()
    if _next_char() != "{":
        raise ValueError("JSON arguments must be an object")
    _skip_whitespaces()

    parsed: list[XtmlArgument] = []
    if idx >= len(s):
        raise ValueError("Unexpected end of JSON object")
    if s[idx] == "}":
        return parsed

    json_decoder = json.JSONDecoder(strict=False)

    def _raw_decode(start_idx: int) -> tuple[object, int]:
        try:
            decoded: object
            end_idx: int
            decoded, end_idx = json_decoder.raw_decode(s, idx=start_idx)
            return decoded, end_idx
        except json.JSONDecodeError as exc:
            raise ValueError(str(exc)) from exc

    while True:
        decoded_key, idx = _raw_decode(idx)
        if not isinstance(decoded_key, str):
            raise ValueError(
                f"JSON object key must be a string, got {decoded_key!r}"
            )
        _skip_whitespaces()
        if _next_char() != ":":
            raise ValueError(f"Expects ':' after {decoded_key}")
        _skip_whitespaces()

        value_start_idx = idx
        decoded_value, idx = _raw_decode(idx)
        value_end_idx = idx

        text = (
            decoded_value
            if isinstance(decoded_value, str)
            else s[value_start_idx:value_end_idx]
        )
        parsed.append((decoded_key, _xtml_type(decoded_value), text))

        _skip_whitespaces()
        c = _next_char()
        _skip_whitespaces()
        if c == "}":
            break
        if c == ",":
            continue
        raise ValueError(f"Expect '}}' or ',', got {c!r}")

    return parsed


def normalize_tool_arguments(
    arguments: object,
) -> tuple[list[XtmlArgument], str | None]:
    """Normalize tool call arguments for XTML rendering."""
    if arguments is None:
        return [], None
    if isinstance(arguments, dict):
        arg_dict = cast(dict[object, object], arguments)
        return [
            (str(key), _xtml_type(value), _xtml_value(value))
            for key, value in arg_dict.items()
        ], None
    if isinstance(arguments, str):
        if arguments == "":
            return [], None
        try:
            return _parse_arguments_object(arguments), None
        except ValueError:
            return [], arguments
    raise TypeError(
        "Kimi K3 tool call arguments must be a dict or a JSON object string."
    )


def normalize_message(message: dict[str, Any]) -> dict[str, Any]:
    normalized = dict(message)

    tools = normalized.get("tools")
    if tools is not None:
        normalized["tools"] = deep_sort_dict(tools)

    raw_tool_calls = normalized.get("tool_calls")
    if not isinstance(raw_tool_calls, list) or not raw_tool_calls:
        return normalized

    normalized_calls: list[Any] = []
    for tool_call in cast(list[object], raw_tool_calls):
        if not isinstance(tool_call, dict):
            normalized_calls.append(tool_call)
            continue

        tc = dict(cast(dict[str, Any], tool_call))
        function = tc.get("function")
        if isinstance(function, dict):
            fn = dict(cast(dict[str, Any], function))
            arguments, json_block = normalize_tool_arguments(fn.get("arguments"))
            fn["arguments"] = arguments
            if json_block is None:
                fn.pop("_xtml_json_block", None)
            else:
                fn["_xtml_json_block"] = json_block
            tc["function"] = fn
        else:
            arguments, json_block = normalize_tool_arguments(tc.get("arguments"))
            tc["arguments"] = arguments
            if json_block is None:
                tc.pop("_xtml_json_block", None)
            else:
                tc["_xtml_json_block"] = json_block
        normalized_calls.append(tc)

    normalized["tool_calls"] = normalized_calls
    return normalized


def _tool_call_id_index(
    tool_calls: object,
) -> dict[str, tuple[int, str | None]]:
    index: dict[str, tuple[int, str | None]] = {}
    if not isinstance(tool_calls, list):
        return index
    for position, tool_call in enumerate(cast(list[object], tool_calls), start=1):
        if not isinstance(tool_call, dict):
            continue
        tc = cast(dict[str, object], tool_call)
        call_id = tc.get("id")
        if call_id is None:
            continue
        key = str(call_id)
        if key in index:
            continue
        function = tc.get("function")
        if isinstance(function, dict):
            raw_name = cast(dict[str, object], function).get("name")
        else:
            raw_name = tc.get("name")
        name = str(raw_name) if raw_name is not None else None
        index[key] = (position, name)
    return index


def normalize_xtml_tool_result_messages(
    messages: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Re-sort consecutive tool results into their preceding assistant ``tool_calls`` order."""
    output: list[dict[str, Any]] = []
    current_index: dict[str, tuple[int, str | None]] = {}
    i = 0
    n = len(messages)

    while i < n:
        message = messages[i]
        role = message.get("role")

        if role == "assistant":
            raw_tcs = message.get("tool_calls")
            current_index = _tool_call_id_index(raw_tcs) if raw_tcs else {}
            output.append(message)
            i += 1
            continue

        if role != "tool":
            output.append(message)
            i += 1
            continue

        run: list[tuple[int | None, int, dict[str, Any], str | None]] = []
        unresolved = False
        offset = 0
        while i < n and messages[i].get("role") == "tool":
            tool_message = messages[i]
            call_id = tool_message.get("tool_call_id", tool_message.get("id"))
            matched = (
                current_index.get(str(call_id)) if call_id is not None else None
            )
            if matched is None:
                unresolved = True
                run.append((None, offset, tool_message, None))
            else:
                position, name = matched
                run.append((position, offset, tool_message, name))
            offset += 1
            i += 1

        if unresolved:
            output.extend(item[2] for item in run)
        else:
            run.sort(key=lambda item: (item[0] or 0, item[1]))
            for _, _, tool_message, name in run:
                if name is None:
                    output.append(tool_message)
                    continue
                resolved = dict(tool_message)
                resolved["tool"] = name
                if "name" in resolved:
                    resolved["name"] = name
                output.append(resolved)

    return output


def _render_content_segments(
    content: object,
    image_state: _ImagePromptState,
) -> list[EncodeSegment]:
    segments: list[EncodeSegment] = []
    if isinstance(content, str):
        _append_text(segments, content, image_state)
    elif isinstance(content, list):
        for part_obj in cast(list[object], content):
            if isinstance(part_obj, str):
                _append_text(segments, part_obj, image_state)
                continue
            if not isinstance(part_obj, dict):
                continue
            part = cast(dict[str, object], part_obj)
            part_type = part.get("type")
            if part_type in ("image", "image_url"):
                segments.extend(
                    _segment(image_state.next_prompt(), allow_special=True)
                )
            elif "text" in part and part["text"] is not None:
                _append_text(segments, part["text"], image_state)
    return segments


def _internal_system_message(message_type: str, body: str) -> list[EncodeSegment]:
    segments: list[EncodeSegment] = []
    segments.extend(
        _open_tag("message", [("role", "system"), ("type", message_type)])
    )
    segments.extend(_text(body.strip()))
    segments.extend(_close_tag("message"))
    segments.extend(_end_of_msg())
    return segments


def _render_assistant_segments(
    message: dict[str, Any],
    image_state: _ImagePromptState,
    thinking: bool = True,
) -> list[EncodeSegment]:
    segments: list[EncodeSegment] = []
    if thinking:
        reasoning_content = message.get("reasoning_content") or message.get(
            "reasoning"
        )
        segments.extend(_open_tag("think"))
        if reasoning_content is not None and str(reasoning_content) != "":
            _append_text(segments, reasoning_content, image_state)
        segments.extend(_close_tag("think"))

    segments.extend(_open_tag("response"))
    segments.extend(_render_content_segments(message.get("content"), image_state))
    segments.extend(_close_tag("response"))

    raw_tool_calls = message.get("tool_calls")
    if isinstance(raw_tool_calls, list) and raw_tool_calls:
        segments.extend(_open_tag("tools"))
        for index, raw_tc in enumerate(cast(list[object], raw_tool_calls), start=1):
            if not isinstance(raw_tc, dict):
                continue
            tc = cast(dict[str, Any], raw_tc)
            raw_fn = tc.get("function", tc)
            fn = cast(dict[str, Any], raw_fn)
            segments.extend(
                _open_tag("call", [("tool", fn["name"]), ("index", index)])
            )
            args = cast(list[XtmlArgument], fn.get("arguments", []))
            json_block = fn.get("_xtml_json_block")
            if json_block is not None:
                segments.extend(_open_tag("json", [("type", "object")]))
                _append_text(segments, json_block, image_state)
                segments.extend(_close_tag("json"))
            else:
                for key, arg_type, arg_text in args:
                    segments.extend(
                        _open_tag("argument", [("key", key), ("type", arg_type)])
                    )
                    _append_text(segments, arg_text, image_state)
                    segments.extend(_close_tag("argument"))
            segments.extend(_close_tag("call"))
        segments.extend(_close_tag("tools"))

    return segments


def _render_tool_declare(
    tools: object, *, dynamic: bool = False
) -> list[EncodeSegment]:
    if dynamic:
        body = (
            "## New Tools Available\n"
            "The system dynamically extends the toolset via lazy-loading.\n"
            "You have access to all existing and extended tools.\n"
            "Here are the specs for the extended tools.\n\n"
            "```json\n"
            f"{_json_compact(tools)}\n"
            "```"
        )
    else:
        body = (
            "# Tools\n"
            "Here are the available tools, described in JSONSchema.\n\n"
            "```json\n"
            f"{_json_compact(tools)}\n"
            "```"
        )
    segments: list[EncodeSegment] = []
    segments.extend(
        _open_tag("message", [("role", "system"), ("type", "tool-declare")])
    )
    segments.extend(_text(body))
    segments.extend(_close_tag("message"))
    segments.extend(_end_of_msg())
    return segments


def build_chat_segments(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    *,
    add_generation_prompt: bool = True,
    thinking: bool = True,
    thinking_effort: str | None = None,
    tool_choice: str | None = None,
    response_format: object = None,
    response_schema: object = None,
    image_prompts: list[str] | None = None,
) -> list[EncodeSegment]:
    """Render an OpenAI-style conversation into Kimi K3.1 XTML segments."""
    ordered = normalize_xtml_tool_result_messages(messages)
    normalized_messages = [normalize_message(m) for m in ordered]
    sorted_tools: list[dict[str, Any]] | None = (
        deep_sort_dict(tools) if tools is not None else None
    )

    resolved_schema = response_schema
    if resolved_schema is None:
        resolved_schema = extract_response_schema(response_format)
    if resolved_schema is not None:
        resolved_schema = deep_sort_dict(resolved_schema)

    image_state = _ImagePromptState(image_prompts)
    segments: list[EncodeSegment] = []

    last_tool_calls: list[dict[str, Any]] | None = None
    tool_index = 0

    if sorted_tools:
        segments.extend(_render_tool_declare(sorted_tools))

    if thinking and thinking_effort is not None:
        if thinking_effort not in VALID_THINKING_EFFORTS:
            raise ValueError(
                f"Unsupported thinking_effort={thinking_effort!r}; "
                f"supported values are {sorted(VALID_THINKING_EFFORTS)}."
            )
        segments.extend(
            _internal_system_message(
                "thinking-effort",
                "`thinking_effort` guides on how much to think in your "
                "thinking channel (not including the response channel), "
                "supported values include `low`, `medium`, `high`, and `max`.\n"
                f"Now the system is invoked with `thinking_effort={thinking_effort}`.",
            )
        )

    for message_index, message in enumerate(normalized_messages):
        role = message.get("role")
        if role == "developer":
            role = "system"

        if role == "user":
            attrs: list[tuple[str, object]] = [("role", "user")]
            if message.get("name"):
                attrs.append(("name", message["name"]))
            segments.extend(_open_tag("message", attrs))
            segments.extend(
                _render_content_segments(message.get("content"), image_state)
            )
            segments.extend(_close_tag("message"))
            segments.extend(_end_of_msg())
        elif role == "system" and message.get("tools"):
            segments.extend(_render_tool_declare(message["tools"], dynamic=True))
        elif role == "system":
            attrs = [("role", "system")]
            if message.get("name"):
                attrs.append(("name", message["name"]))
            segments.extend(_open_tag("message", attrs))
            segments.extend(
                _render_content_segments(message.get("content"), image_state)
            )
            segments.extend(_close_tag("message"))
            segments.extend(_end_of_msg())
        elif role == "tool":
            tool_index += 1
            tool_name = message.get("tool", message.get("name"))
            if (
                tool_name is None
                and last_tool_calls is not None
                and tool_index <= len(last_tool_calls)
            ):
                tc = last_tool_calls[tool_index - 1]
                raw_fn = tc.get("function", tc)
                fn = cast(dict[str, Any], raw_fn)
                tool_name = fn["name"]
            if tool_name is None:
                raise ValueError(
                    "Kimi K3 tool messages need a resolvable tool name: "
                    "carry `tool`/`name`, or match a preceding assistant "
                    "tool_call by order."
                )
            segments.extend(
                _open_tag(
                    "message",
                    [("role", "tool"), ("tool", tool_name), ("index", tool_index)],
                )
            )
            segments.extend(
                _render_content_segments(message.get("content"), image_state)
            )
            segments.extend(_close_tag("message"))
            segments.extend(_end_of_msg())
        elif role == "assistant":
            raw_tcs = message.get("tool_calls")
            last_tool_calls = (
                cast(list[dict[str, Any]], raw_tcs)
                if isinstance(raw_tcs, list)
                else None
            )
            tool_index = 0
            attrs = [("role", "assistant")]
            if message.get("name"):
                attrs.append(("name", message["name"]))
            segments.extend(_open_tag("message", attrs))
            segments.extend(
                _render_assistant_segments(message, image_state, thinking)
            )
            segments.extend(_close_tag("message"))
            segments.extend(_end_of_msg())
        else:
            raise ValueError(
                f"Unknown message role {role!r} at index {message_index}."
            )

    if tool_choice == "required":
        segments.extend(
            _internal_system_message(
                "tool-choice",
                "The system is invoked with `tool_choice=required`.\n"
                "You MUST call tools in the next message.",
            )
        )
    elif tool_choice == "none":
        segments.extend(
            _internal_system_message(
                "tool-choice",
                "The system is invoked with `tool_choice=none`.\n"
                "You MUST NOT call any tools in the next message.",
            )
        )

    rf_type = (
        _get_value(response_format, "type", response_format)
        if isinstance(response_format, dict)
        else response_format
    )
    if rf_type == "json_object":
        segments.extend(
            _internal_system_message(
                "response-format",
                "The system is invoked with `response_format=json_object`.\n"
                "Your response must be raw JSON data without markdown code "
                "blocks (```json) or any additional formatting.",
            )
        )
    elif rf_type == "json_schema":
        schema = _json_compact(resolved_schema)
        segments.extend(
            _internal_system_message(
                "response-format",
                "The system is invoked with `response_format=json_schema`.\n"
                "Your response must be raw JSON data without markdown code "
                "blocks (```json) or any additional formatting.\n"
                "The JSON data must match the following schema:\n"
                f"```json\n{schema}\n```",
            )
        )

    if add_generation_prompt:
        segments.extend(_open_tag("message", [("role", "assistant")]))
        segments.extend(_open_tag("think" if thinking else "response"))

    image_state.assert_consumed()
    return segments


def render_chat(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    *,
    add_generation_prompt: bool = True,
    thinking: bool = True,
    thinking_effort: str | None = None,
    tool_choice: str | None = None,
    response_format: object = None,
    response_schema: object = None,
    image_prompts: list[str] | None = None,
) -> str:
    """Render an OpenAI-style conversation into a single XTML prompt string."""
    segments = build_chat_segments(
        messages,
        tools=tools,
        add_generation_prompt=add_generation_prompt,
        thinking=thinking,
        thinking_effort=thinking_effort,
        tool_choice=tool_choice,
        response_format=response_format,
        response_schema=response_schema,
        image_prompts=image_prompts,
    )
    return "".join(seg.text for seg in segments)
