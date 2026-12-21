import json
from collections.abc import Generator

from exo.shared.types.api import FinishReason
from exo.shared.types.worker.runner_response import GenerationResponse, ToolCallResponse
from exo.worker.engines.mlx.models.kimi_k31.parser import (
    parse_kimi_k31,
    parse_tool_calls,
)


def _stream(
    chunks: list[tuple[str, bool, FinishReason | None]],
) -> Generator[GenerationResponse | None]:
    for idx, (text, is_thinking, finish_reason) in enumerate(chunks):
        yield GenerationResponse(
            text=text,
            token=idx,
            is_thinking=is_thinking,
            finish_reason=finish_reason,
        )


def _collect(
    chunks: list[tuple[str, bool, FinishReason | None]],
) -> tuple[str, str, list[ToolCallResponse]]:
    thinking_parts: list[str] = []
    content_parts: list[str] = []
    tool_responses: list[ToolCallResponse] = []

    for out in parse_kimi_k31(_stream(chunks)):
        if isinstance(out, ToolCallResponse):
            tool_responses.append(out)
        elif out is not None:
            if out.is_thinking:
                thinking_parts.append(out.text)
            else:
                content_parts.append(out.text)
    return "".join(thinking_parts), "".join(content_parts), tool_responses


def test_response_after_thinking_parser() -> None:
    thinking, content, tools = _collect(
        [
            ("Let me think.", True, None),
            ("<|open|>response<|sep|>", False, None),
            ("Hello, ", False, None),
            ("world!", False, None),
            ("<|close|>response<|sep|><|close|>message<|sep|>", False, "stop"),
        ]
    )
    assert thinking == "Let me think."
    assert content == "Hello, world!"
    assert tools == []


def test_standalone_think_and_response() -> None:
    thinking, content, tools = _collect(
        [
            ("<|open|>think<|sep|>Step 1<|close|>think<|sep|>", False, None),
            ("<|open|>response<|sep|>Done.<|close|>response<|sep|>", False, "stop"),
        ]
    )
    assert thinking == "Step 1"
    assert content == "Done."
    assert tools == []


def test_typed_and_parallel_tool_calls() -> None:
    payload = (
        "<|open|>response<|sep|>Checking now.<|close|>response<|sep|>"
        "<|open|>tools<|sep|>"
        '<|open|>call tool="get_weather" index="1"<|sep|>'
        '<|open|>argument key="city" type="string"<|sep|>Paris<|close|>argument<|sep|>'
        '<|open|>argument key="days" type="number"<|sep|>3<|close|>argument<|sep|>'
        '<|open|>argument key="metric" type="boolean"<|sep|>true<|close|>argument<|sep|>'
        '<|open|>argument key="extra" type="null"<|sep|>null<|close|>argument<|sep|>'
        '<|open|>argument key="tags" type="array"<|sep|>["a", "b"]<|close|>argument<|sep|>'
        '<|open|>argument key="opts" type="object"<|sep|>{"k": 1}<|close|>argument<|sep|>'
        "<|close|>call<|sep|>"
        '<|open|>call tool="search&amp;rank" index="2"<|sep|>'
        '<|open|>json type="object"<|sep|>{"q": "mlx"}<|close|>json<|sep|>'
        "<|close|>call<|sep|>"
        "<|close|>tools<|sep|>"
        "<|close|>message<|sep|><|end_of_msg|>"
    )
    # Stream character by character to verify marker splitting across arbitrary boundaries.
    chunks: list[tuple[str, bool, FinishReason | None]] = [
        (ch, False, None) for ch in payload[:-1]
    ]
    chunks.append((payload[-1], False, "stop"))

    thinking, content, tool_responses = _collect(chunks)
    assert thinking == ""
    assert content == "Checking now."
    assert len(tool_responses) == 1
    calls = tool_responses[0].tool_calls
    assert len(calls) == 2

    assert calls[0].name == "get_weather"
    assert json.loads(calls[0].arguments) == {
        "city": "Paris",
        "days": 3,
        "metric": True,
        "extra": None,
        "tags": ["a", "b"],
        "opts": {"k": 1},
    }
    assert calls[1].name == "search&rank"
    assert json.loads(calls[1].arguments) == {"q": "mlx"}


def test_parse_tool_calls_malformed_returns_none_and_falls_back() -> None:
    assert parse_tool_calls("garbage") is None
    _thinking, content, tools = _collect(
        [
            ("<|open|>tools<|sep|>not-a-call<|close|>tools<|sep|>", False, "stop"),
        ]
    )
    assert tools == []
    assert "not-a-call" in content
