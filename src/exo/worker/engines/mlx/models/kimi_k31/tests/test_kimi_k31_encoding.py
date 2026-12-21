import json
from typing import Any

import pytest

from exo.shared.types.common import ModelId
from exo.shared.types.text_generation import (
    InputMessage,
    InputMessageContent,
    ReasoningEffort,
    TextGenerationTaskParams,
)
from exo.worker.engines.mlx.models.kimi_k31 import prompt
from exo.worker.engines.mlx.models.kimi_k31.encoding import (
    IMAGE_PLACEHOLDER,
    build_chat_segments,
    render_chat,
)


def _task(
    model: str = "moonshotai/Kimi-K3.1-Pro",
    *,
    enable_thinking: bool | None = None,
    reasoning_effort: ReasoningEffort | None = None,
    tools: list[dict[str, Any]] | None = None,
) -> TextGenerationTaskParams:
    return TextGenerationTaskParams(
        model=ModelId(model),
        input=[InputMessage(role="user", content=InputMessageContent("hi"))],
        enable_thinking=enable_thinking,
        reasoning_effort=reasoning_effort,
        tools=tools,
    )


def test_thinking_on_and_off_generation_suffix() -> None:
    messages: list[dict[str, Any]] = [{"role": "user", "content": "Hello"}]
    with_thinking = render_chat(messages, thinking=True)
    assert with_thinking.endswith(
        '<|open|>message role="assistant"<|sep|><|open|>think<|sep|>'
    )
    without_thinking = render_chat(messages, thinking=False)
    assert without_thinking.endswith(
        '<|open|>message role="assistant"<|sep|><|open|>response<|sep|>'
    )


@pytest.mark.parametrize(
    ("effort", "expected"),
    [
        ("minimal", "low"),
        ("low", "low"),
        ("medium", None),
        ("high", "high"),
        ("xhigh", "max"),
        ("none", None),
        (None, None),
    ],
)
def test_reasoning_effort_mapping(
    effort: ReasoningEffort | None, expected: str | None
) -> None:
    task = _task(reasoning_effort=effort)
    assert prompt.reasoning_effort(task) == expected

    rendered = prompt.encode_prompt([{"role": "user", "content": "Solve"}], task)
    if expected is None:
        assert 'type="thinking-effort"' not in rendered
    else:
        assert f"`thinking_effort={expected}`" in rendered


def test_multi_turn_with_tools_and_out_of_order_tool_results() -> None:
    tools: list[dict[str, Any]] = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                },
            },
        }
    ]
    messages: list[dict[str, Any]] = [
        {"role": "developer", "content": "Be concise."},
        {"role": "user", "content": "Weather in Paris and Rome?"},
        {
            "role": "assistant",
            "reasoning_content": "Call both.",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_a",
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "arguments": json.dumps({"city": "Paris", "days": 2}),
                    },
                },
                {
                    "id": "call_b",
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "arguments": {"city": "Rome", "unit": None, "metric": True},
                    },
                },
            ],
        },
        # Out of order tool results should be re-sorted to match call_a then call_b
        {"role": "tool", "tool_call_id": "call_b", "content": "25C"},
        {"role": "tool", "tool_call_id": "call_a", "content": "18C"},
    ]

    rendered = render_chat(messages, tools=tools, thinking=True)
    assert 'type="tool-declare"' in rendered
    assert '<|open|>message role="system"<|sep|>Be concise.<|close|>message<|sep|>' in rendered
    assert '<|open|>think<|sep|>Call both.<|close|>think<|sep|>' in rendered
    assert '<|open|>call tool="get_weather" index="1"<|sep|>' in rendered
    assert '<|open|>argument key="city" type="string"<|sep|>Paris<|close|>argument<|sep|>' in rendered
    assert '<|open|>argument key="days" type="number"<|sep|>2<|close|>argument<|sep|>' in rendered
    assert '<|open|>argument key="unit" type="null"<|sep|>null<|close|>argument<|sep|>' in rendered
    assert '<|open|>argument key="metric" type="boolean"<|sep|>true<|close|>argument<|sep|>' in rendered

    paris_pos = rendered.index('role="tool" tool="get_weather" index="1"<|sep|>18C')
    rome_pos = rendered.index('role="tool" tool="get_weather" index="2"<|sep|>25C')
    assert paris_pos < rome_pos


def test_tool_choice_and_response_format() -> None:
    messages: list[dict[str, Any]] = [{"role": "user", "content": "Return JSON"}]
    rendered = render_chat(
        messages,
        tool_choice="required",
        response_format={
            "type": "json_schema",
            "json_schema": {
                "name": "answer",
                "schema": {"type": "object", "properties": {"ok": {"type": "boolean"}}},
            },
        },
        thinking=False,
    )
    assert 'type="tool-choice"' in rendered
    assert "tool_choice=required" in rendered
    assert 'type="response-format"' in rendered
    assert "response_format=json_schema" in rendered
    assert '{"properties":{"ok":{"type":"boolean"}},"type":"object"}' in rendered


def test_image_placeholders_preserved_or_substituted() -> None:
    messages: list[dict[str, Any]] = [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}},
                {"type": "text", "text": "What is this?"},
            ],
        }
    ]
    raw = render_chat(messages, thinking=True)
    assert IMAGE_PLACEHOLDER in raw
    assert "What is this?" in raw

    expanded_segments = build_chat_segments(
        messages,
        thinking=True,
        image_prompts=["<|media_begin|>image 28x28<|media_content|><|media_pad|><|media_end|>"],
    )
    assert any(
        seg.allow_special and "<|media_pad|>" in seg.text for seg in expanded_segments
    )


def test_prompt_applies_to_and_strips_old_think_tags() -> None:
    assert prompt.applies_to(_task("moonshotai/Kimi-K3.1-Pro"))
    assert prompt.applies_to(_task("moonshotai/kimi-k31-pro"))
    assert not prompt.applies_to(_task("moonshotai/Kimi-K2.6"))

    task = _task(enable_thinking=False)
    rendered = prompt.encode_prompt(
        [
            {"role": "user", "content": "q"},
            {
                "role": "assistant",
                "content": "<|open|>think<|sep|>old thought<|close|>think<|sep|>clean answer",
            },
            {"role": "user", "content": "q2"},
        ],
        task,
    )
    assert "old thought" not in rendered
    assert "clean answer" in rendered
