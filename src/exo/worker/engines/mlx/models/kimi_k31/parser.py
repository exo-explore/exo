"""Kimi K3.1 Pro XTML output parser: response channel and typed tool calls.

An assistant turn in Kimi K3.1 XTML looks like::

    <|open|>think<|sep|>...reasoning...<|close|>think<|sep|>
    <|open|>response<|sep|>...answer...<|close|>response<|sep|>
    <|open|>tools<|sep|>
    <|open|>call tool="get_weather" index="1"<|sep|>
    <|open|>argument key="city" type="string"<|sep|>Paris<|close|>argument<|sep|>
    <|open|>argument key="days" type="number"<|sep|>3<|close|>argument<|sep|>
    <|close|>call<|sep|>
    <|close|>tools<|sep|>
    <|close|>message<|sep|><|end_of_msg|>

When wired after EXO's ``parse_thinking_models`` (``after_thinking_parser=True``), the
``<|open|>think<|sep|>...<|close|>think<|sep|>`` prefix is already streamed with
``is_thinking=True`` and passed straight through here. If invoked standalone, this parser
also handles ``think`` blocks directly.
"""

from __future__ import annotations

import html
import json
import re
from collections.abc import Generator
from typing import Literal

from exo.api.types import ToolCallItem
from exo.shared.types.worker.runner_response import GenerationResponse, ToolCallResponse
from exo.worker.engines.mlx.models.kimi_k31.encoding import (
    CLOSE_TOKEN,
    END_OF_MSG_TOKEN,
    OPEN_TOKEN,
    SEP_TOKEN,
)

_OPEN_THINK = f"{OPEN_TOKEN}think{SEP_TOKEN}"
_CLOSE_THINK = f"{CLOSE_TOKEN}think{SEP_TOKEN}"
_OPEN_RESPONSE = f"{OPEN_TOKEN}response{SEP_TOKEN}"
_CLOSE_RESPONSE = f"{CLOSE_TOKEN}response{SEP_TOKEN}"
_OPEN_TOOLS = f"{OPEN_TOKEN}tools{SEP_TOKEN}"
_CLOSE_TOOLS = f"{CLOSE_TOKEN}tools{SEP_TOKEN}"
_CLOSE_MESSAGE = f"{CLOSE_TOKEN}message{SEP_TOKEN}"

_STRUCTURAL_TAGS: tuple[str, ...] = (
    _OPEN_THINK,
    _CLOSE_THINK,
    _OPEN_RESPONSE,
    _CLOSE_RESPONSE,
    _OPEN_TOOLS,
    _CLOSE_TOOLS,
    _CLOSE_MESSAGE,
    END_OF_MSG_TOKEN,
)

_CALL_RE = re.compile(
    re.escape(OPEN_TOKEN)
    + r'call\b[^<]*?\btool="([^"]*)"[^<]*?'
    + re.escape(SEP_TOKEN)
    + r"(.*?)"
    + re.escape(f"{CLOSE_TOKEN}call{SEP_TOKEN}"),
    re.DOTALL,
)

_ARG_RE = re.compile(
    re.escape(OPEN_TOKEN)
    + r'argument\b[^<]*?\bkey="([^"]*)"[^<]*?\btype="([^"]*)"[^<]*?'
    + re.escape(SEP_TOKEN)
    + r"(.*?)"
    + re.escape(f"{CLOSE_TOKEN}argument{SEP_TOKEN}"),
    re.DOTALL,
)

_JSON_BLOCK_RE = re.compile(
    re.escape(OPEN_TOKEN)
    + r"json\b[^<]*?"
    + re.escape(SEP_TOKEN)
    + r"(.*?)"
    + re.escape(f"{CLOSE_TOKEN}json{SEP_TOKEN}"),
    re.DOTALL,
)


def _decode_xtml_value(raw: str, xtml_type: str) -> object:
    if xtml_type == "string":
        return raw
    if xtml_type == "null":
        return None
    if xtml_type in ("number", "boolean", "object", "array"):
        try:
            decoded: object = json.loads(raw)
            return decoded
        except json.JSONDecodeError:
            return raw
    return raw


def parse_tool_calls(body: str) -> list[ToolCallItem] | None:
    """Parse the contents inside ``<|open|>tools<|sep|>...<|close|>tools<|sep|>``."""
    calls: list[ToolCallItem] = []
    pos = 0
    for match in _CALL_RE.finditer(body):
        if body[pos : match.start()].strip():
            return None
        pos = match.end()
        tool_name = html.unescape(match.group(1))
        call_body = match.group(2)

        json_match = _JSON_BLOCK_RE.fullmatch(call_body.strip())
        if json_match is not None:
            raw_json = json_match.group(1).strip()
            try:
                parsed_obj: object = json.loads(raw_json)
                args_str = json.dumps(parsed_obj, ensure_ascii=False)
            except json.JSONDecodeError:
                args_str = raw_json
            calls.append(ToolCallItem(name=tool_name, arguments=args_str))
            continue

        arguments: dict[str, object] = {}
        arg_pos = 0
        for arg_match in _ARG_RE.finditer(call_body):
            if call_body[arg_pos : arg_match.start()].strip():
                return None
            arg_pos = arg_match.end()
            key = html.unescape(arg_match.group(1))
            arg_type = html.unescape(arg_match.group(2))
            arguments[key] = _decode_xtml_value(arg_match.group(3), arg_type)
        if call_body[arg_pos:].strip():
            return None
        calls.append(
            ToolCallItem(
                name=tool_name,
                arguments=json.dumps(arguments, ensure_ascii=False),
            )
        )

    if body[pos:].strip() or not calls:
        return None
    return calls


def _partial_tag_suffix_len(buf: str, candidates: tuple[str, ...]) -> int:
    """Length of the longest suffix of ``buf`` that is a strict prefix of any candidate."""
    max_len = 0
    for tag in candidates:
        upper = min(len(buf), len(tag) - 1)
        for k in range(upper, max_len, -1):
            if buf.endswith(tag[:k]):
                max_len = k
                break
    return max_len


def _find_next_tag(
    buf: str, candidates: tuple[str, ...]
) -> tuple[int, str] | None:
    best_idx = -1
    best_tag = ""
    for tag in candidates:
        idx = buf.find(tag)
        if idx != -1 and (best_idx == -1 or idx < best_idx):
            best_idx = idx
            best_tag = tag
    if best_idx == -1:
        return None
    return best_idx, best_tag


_State = Literal["content", "think", "tools", "closed"]


class _XtmlTurn:
    """Streaming state machine for Kimi K3.1 XTML assistant turns."""

    def __init__(self) -> None:
        self.state: _State = "content"
        self.buf: str = ""
        self.tool_buf: str = ""
        self.tool_calls: list[ToolCallItem] = []

    def feed(self, text: str) -> list[tuple[str, bool]]:
        pieces: list[tuple[str, bool]] = []
        self.buf += text

        while self.buf:
            if self.state == "tools":
                end_idx = self.buf.find(_CLOSE_TOOLS)
                if end_idx != -1:
                    self.tool_buf += self.buf[:end_idx]
                    self.buf = self.buf[end_idx + len(_CLOSE_TOOLS) :]
                    pieces.extend(self._finish_tools())
                    self.state = "content"
                    continue
                keep = _partial_tag_suffix_len(self.buf, (_CLOSE_TOOLS,))
                if keep < len(self.buf):
                    self.tool_buf += self.buf[: len(self.buf) - keep]
                    self.buf = self.buf[len(self.buf) - keep :]
                break

            found = _find_next_tag(self.buf, _STRUCTURAL_TAGS)
            if found is not None:
                idx, tag = found
                before = self.buf[:idx]
                self.buf = self.buf[idx + len(tag) :]
                if before and self.state != "closed":
                    pieces.append((before, self.state == "think"))
                self._handle_tag(tag)
                continue

            keep = _partial_tag_suffix_len(self.buf, _STRUCTURAL_TAGS)
            if keep < len(self.buf):
                emit = self.buf[: len(self.buf) - keep]
                self.buf = self.buf[len(self.buf) - keep :]
                if self.state != "closed":
                    pieces.append((emit, self.state == "think"))
            break

        return pieces

    def _handle_tag(self, tag: str) -> None:
        if tag == _OPEN_THINK:
            self.state = "think"
        elif tag == _CLOSE_THINK:
            self.state = "content"
        elif tag == _OPEN_RESPONSE:
            self.state = "content"
        elif tag == _CLOSE_RESPONSE:
            # Stay ready for optional <|open|>tools<|sep|> or <|close|>message<|sep|>.
            self.state = "content"
        elif tag == _OPEN_TOOLS:
            self.state = "tools"
            self.tool_buf = ""
        elif tag in (_CLOSE_MESSAGE, END_OF_MSG_TOKEN):
            self.state = "closed"

    def _finish_tools(self) -> list[tuple[str, bool]]:
        raw = self.tool_buf
        self.tool_buf = ""
        parsed = parse_tool_calls(raw)
        if parsed is None:
            return [(f"{_OPEN_TOOLS}{raw}{_CLOSE_TOOLS}", False)]
        self.tool_calls.extend(parsed)
        return []

    def end_turn(self) -> list[tuple[str, bool]]:
        pieces: list[tuple[str, bool]] = []
        if self.state == "tools":
            raw = self.tool_buf + self.buf
            self.tool_buf = ""
            self.buf = ""
            parsed = parse_tool_calls(raw)
            if parsed is not None:
                self.tool_calls.extend(parsed)
            elif raw:
                pieces.append((f"{_OPEN_TOOLS}{raw}", False))
            return pieces

        if self.buf and self.state != "closed":
            pieces.append((self.buf, self.state == "think"))
        self.buf = ""
        return pieces


def parse_kimi_k31(
    responses: Generator[GenerationResponse | None],
) -> Generator[GenerationResponse | ToolCallResponse | None]:
    turn = _XtmlTurn()
    for response in responses:
        if response is None:
            yield None
            continue

        # Pass thinking chunks produced by parse_thinking_models straight through.
        if response.is_thinking:
            if response.finish_reason is None:
                yield response
                continue
            pieces = turn.end_turn()
            for text, is_thinking in pieces:
                yield response.model_copy(
                    update={
                        "text": text,
                        "is_thinking": is_thinking,
                        "finish_reason": None,
                        "stats": None,
                        "usage": None,
                    }
                )
            if turn.tool_calls:
                yield ToolCallResponse(
                    tool_calls=turn.tool_calls,
                    usage=response.usage,
                    stats=response.stats,
                )
            else:
                yield response
            return

        pieces = turn.feed(response.text)
        if response.finish_reason is None:
            for text, is_thinking in pieces:
                yield response.model_copy(
                    update={"text": text, "is_thinking": is_thinking}
                )
            continue

        pieces.extend(turn.end_turn())
        last_text, last_thinking = pieces.pop() if pieces else ("", False)
        if turn.tool_calls and last_text:
            pieces.append((last_text, last_thinking))
            last_text = ""
        for text, is_thinking in pieces:
            yield response.model_copy(
                update={
                    "text": text,
                    "is_thinking": is_thinking,
                    "finish_reason": None,
                    "stats": None,
                    "usage": None,
                }
            )
        if turn.tool_calls:
            yield ToolCallResponse(
                tool_calls=turn.tool_calls,
                usage=response.usage,
                stats=response.stats,
            )
        else:
            yield response.model_copy(
                update={"text": last_text, "is_thinking": last_thinking}
            )
        return
