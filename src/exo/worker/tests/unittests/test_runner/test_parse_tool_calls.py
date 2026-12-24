"""Tests for parse_tool_calls generator, especially unclosed tool call handling."""

import itertools
import json
from collections.abc import Generator, Iterable
from typing import Any

import pytest

from exo.api.types import (
    CompletionTokensDetails,
    PromptTokensDetails,
    Usage,
)
from exo.shared.types.worker.runner_response import GenerationResponse, ToolCallResponse
from exo.worker.runner.llm_inference.model_output_parsers import parse_tool_calls
from exo.worker.runner.llm_inference.tool_parsers import make_mlx_parser


def _make_responses(texts: list[str]) -> Generator[GenerationResponse]:
    """Create a sequence of GenerationResponses from text strings."""
    for i, text in enumerate(texts):
        is_last = i == len(texts) - 1
        yield GenerationResponse(
            text=text,
            token=i,
            finish_reason="stop" if is_last else None,
            usage=None,
        )


def _dummier_parser(text: str, _tools: object = None) -> dict[str, Any]:
    return {"name": "test_fn", "arguments": {"arg": text}}


_dummy_parser = make_mlx_parser("<tool_call>", "</tool_call>", _dummier_parser)


class TestParseToolCalls:
    """Tests for parse_tool_calls generator."""

    def test_closed_tool_call_works_normally(self):
        """Normal tool call flow should not be affected."""
        texts = ["<tool_call>", "test_fn", "</tool_call>"]
        results = list(
            parse_tool_calls(
                _make_responses(texts),
                _dummy_parser,
                tools=None,
            )
        )

        assert len(results) == 1
        assert isinstance(results[0], ToolCallResponse)

    def test_no_tool_call_passes_through(self):
        """Responses without tool calls should pass through unchanged."""
        texts = ["Hello", " world"]
        results = list(
            parse_tool_calls(
                _make_responses(texts),
                _dummy_parser,
                tools=None,
            )
        )

        assert len(results) == 2
        assert all(isinstance(r, GenerationResponse) for r in results)
        r0 = results[0]
        r1 = results[1]
        assert isinstance(r0, GenerationResponse)
        assert isinstance(r1, GenerationResponse)
        assert r0.text == "Hello"
        assert r1.text == " world"
        assert r1.finish_reason == "stop"

    def test_failed_parse_yields_text(self):
        """When tool call parsing fails, the text should be yielded as-is."""

        def _failing_parser(text: str, _tools: object = None) -> dict[str, Any]:
            raise ValueError("parse failed")

        texts = ["<tool_call>", "bad content", "</tool_call>"]
        results = list(
            parse_tool_calls(
                _make_responses(texts),
                make_mlx_parser("<tool_call>", "</tool_call>", _failing_parser),
                tools=None,
            )
        )

        assert len(results) == 1
        assert isinstance(results[0], GenerationResponse)
        assert results[0].text == "<tool_call>bad content</tool_call>"
        # The model's output, not a failed request: it finishes as the model finished
        assert results[0].finish_reason == "stop"

    def test_malformed_qwen_tool_call_is_returned_as_text(self):
        """What Qwen3.8 once wrote, unprompted, during a 24 h soak: its parser rejects it, and the
        request used to fail with a 500."""
        from mlx_lm.tool_parsers import qwen3_coder

        parser = make_mlx_parser(
            qwen3_coder.tool_call_start,
            qwen3_coder.tool_call_end,
            qwen3_coder.parse_tool_call,
        )
        texts = ["<tool_call>", "\n</function=\n", "</tool_call>"]
        results = list(parse_tool_calls(_make_responses(texts), parser, tools=None))

        assert len(results) == 1
        assert isinstance(results[0], GenerationResponse)
        assert results[0].text == "<tool_call>\n</function=\n</tool_call>"
        assert results[0].finish_reason == "stop"

    def test_string_arguments_that_look_like_json_stay_strings(self):
        """mlx-lm's glm47 parser (GLM-4.5 and later, Flint) decodes an argument value as
        JSON unless the tool's schema says it is a string, so it needs the request's
        tools. Without them a file's content came back as an object or a number."""
        from mlx_lm.tool_parsers import glm47

        parser = make_mlx_parser(
            glm47.tool_call_start, glm47.tool_call_end, glm47.parse_tool_call
        )
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "write_file",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string"},
                            "content": {"type": "string"},
                            "mode": {"type": "integer"},
                        },
                    },
                },
            }
        ]
        texts = [
            "<tool_call>",
            "write_file<arg_key>path</arg_key><arg_value>package.json</arg_value>",
            '<arg_key>content</arg_key><arg_value>{"name": "demo"}</arg_value>',
            "<arg_key>mode</arg_key><arg_value>420</arg_value>",
            "</tool_call>",
        ]
        results = list(parse_tool_calls(_make_responses(texts), parser, tools))

        assert len(results) == 1
        assert isinstance(results[0], ToolCallResponse)
        assert results[0].tool_calls[0].name == "write_file"
        assert json.loads(results[0].tool_calls[0].arguments) == {
            "path": "package.json",
            "content": '{"name": "demo"}',
            "mode": 420,
        }

    def test_text_after_a_failed_parse_keeps_coming(self):
        """A malformed tool call mid-answer doesn't cut off the rest of the answer."""

        def _failing_parser(text: str, _tools: object = None) -> dict[str, Any]:
            raise ValueError("parse failed")

        texts = ["<tool_call>", "</function=", "</tool_call>", " and", " more"]
        results = list(
            parse_tool_calls(
                _make_responses(texts),
                make_mlx_parser("<tool_call>", "</tool_call>", _failing_parser),
                tools=None,
            )
        )

        assert [r.text for r in results if isinstance(r, GenerationResponse)] == [
            "<tool_call></function=</tool_call>",
            " and",
            " more",
        ]
        last = results[-1]
        assert isinstance(last, GenerationResponse)
        assert last.finish_reason == "stop"

    def test_unclosed_tool_call_at_the_end_yields_text(self):
        """Generation ending inside a tool call gives back what was written, not an error."""
        texts = ["<tool_call>", "test_fn", " unfinished"]
        results = list(
            parse_tool_calls(
                _make_responses(texts),
                _dummy_parser,
                tools=None,
            )
        )

        assert len(results) == 1
        assert isinstance(results[0], GenerationResponse)
        assert results[0].text == "<tool_call>test_fn unfinished"
        assert results[0].finish_reason == "stop"

    def test_tool_schema_coerces_string_arguments_to_expected_types(self):
        """Tool argument values should be coerced using provided JSON schema."""

        def _parser_with_string_args(
            _text: str, _tools: object = None
        ) -> dict[str, Any]:
            return {
                "name": "process",
                "arguments": {
                    "action": "output",
                    "id": "0",
                    "verbose": "true",
                    "temperature": "0.75",
                },
            }

        tools = [
            {
                "type": "function",
                "function": {
                    "name": "process",
                    "description": "Manage background processes",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "action": {"type": "string"},
                            "id": {"type": "integer"},
                            "verbose": {"type": "boolean"},
                            "temperature": {"type": "number"},
                        },
                        "required": ["action"],
                    },
                },
            }
        ]

        results = list(
            parse_tool_calls(
                _make_responses(["<tool_call>", "process", "</tool_call>"]),
                make_mlx_parser(
                    "<tool_call>", "</tool_call>", _parser_with_string_args
                ),
                tools,
            )
        )

        assert len(results) == 1
        assert isinstance(results[0], ToolCallResponse)

        args = json.loads(results[0].tool_calls[0].arguments)  # pyright: ignore[reportAny]
        assert args == {
            "action": "output",
            "id": 0,
            "verbose": True,
            "temperature": 0.75,
        }

    def test_schema_coercion_skips_unknown_tools(self):
        """If no matching tool schema exists, arguments should remain unchanged."""

        def _parser_with_string_id(_text: str, _tools: object = None) -> dict[str, Any]:
            return {
                "name": "process",
                "arguments": {"action": "output", "id": "0"},
            }

        tools = [
            {
                "type": "function",
                "function": {
                    "name": "different_tool",
                    "parameters": {
                        "type": "object",
                        "properties": {"id": {"type": "integer"}},
                    },
                },
            }
        ]

        results = list(
            parse_tool_calls(
                _make_responses(["<tool_call>", "process", "</tool_call>"]),
                make_mlx_parser("<tool_call>", "</tool_call>", _parser_with_string_id),
                tools,
            )
        )

        assert len(results) == 1
        assert isinstance(results[0], ToolCallResponse)

        args = json.loads(results[0].tool_calls[0].arguments)  # pyright: ignore[reportAny]
        assert args == {"action": "output", "id": "0"}


def _echo_parser(text: str, _tools: object = None) -> dict[str, Any]:
    return {"name": text, "arguments": {}}


_echo_tool_parser = make_mlx_parser("<tool_call>", "</tool_call>", _echo_parser)


def _parse_echo(
    responses: Generator[GenerationResponse | None],
) -> list[GenerationResponse | ToolCallResponse | None]:
    return list(parse_tool_calls(responses, _echo_tool_parser, tools=None))


def _text(results: Iterable[GenerationResponse | ToolCallResponse | None]) -> str:
    return "".join(r.text for r in results if isinstance(r, GenerationResponse))


def _called(
    results: Iterable[GenerationResponse | ToolCallResponse | None],
) -> list[str]:
    return [
        call.name
        for r in results
        if isinstance(r, ToolCallResponse)
        for call in r.tool_calls
    ]


class TestMarkersAcrossChunks:
    """A chunk is whatever the detokenizer had ready, so a marker can share one with other
    text or be spread over several."""

    def test_text_before_the_marker_in_the_same_chunk(self):
        results = _parse_echo(
            _make_responses(["Let me check.<tool_call>", "get_weather", "</tool_call>"])
        )

        assert _text(results) == "Let me check."
        assert _called(results) == ["get_weather"]

    def test_every_way_to_cut_a_message_in_three(self):
        message = "Sure. <tool_call>get_weather</tool_call>"
        for first, second in itertools.combinations(range(1, len(message)), 2):
            chunks = [message[:first], message[first:second], message[second:]]
            results = _parse_echo(_make_responses(chunks))

            assert _text(results) == "Sure. ", chunks
            assert _called(results) == ["get_weather"], chunks

    @pytest.mark.parametrize("chunk_size", [1, 2, 3, 7, 1000])
    def test_calls_written_back_to_back(self, chunk_size: int):
        message = "<tool_call>first</tool_call><tool_call>second</tool_call>"
        batches = itertools.batched(message, chunk_size, strict=False)
        chunks = ["".join(characters) for characters in batches]
        results = _parse_echo(_make_responses(chunks))

        assert _text(results) == ""
        assert _called(results) == ["first", "second"]

    def test_text_that_only_looks_like_a_marker_is_kept(self):
        chunks = ["if a <", " b: <tool", "box> <", "tool_"]
        results = _parse_echo(_make_responses(chunks))

        assert [r.text for r in results if isinstance(r, GenerationResponse)] == chunks
        assert [
            r.finish_reason for r in results if isinstance(r, GenerationResponse)
        ] == [None, None, None, "stop"]

    def test_only_a_possible_marker_is_held_back(self):
        """Text streams as it is written; None (no token yet) still gets through while a
        chunk is held."""

        def responses() -> Generator[GenerationResponse | None]:
            for text in ["Hello", " <", " world"]:
                yield GenerationResponse(text=text, token=0, usage=None)
                yield None

        results = _parse_echo(responses())

        assert [
            r.text if isinstance(r, GenerationResponse) else r for r in results
        ] == [
            "Hello",
            None,
            None,
            " <",
            " world",
            None,
        ]

    def test_a_split_chunk_finishes_once(self):
        """The finish reason and usage of a chunk that is cut in two go with its end."""
        usage = Usage(
            prompt_tokens=1,
            completion_tokens=2,
            total_tokens=3,
            prompt_tokens_details=PromptTokensDetails(),
            completion_tokens_details=CompletionTokensDetails(),
        )
        only = GenerationResponse(
            text="Sure.<tool_call>get_weather</tool_call>",
            token=0,
            finish_reason="stop",
            usage=usage,
        )
        text, call = _parse_echo(response for response in [only])

        assert isinstance(text, GenerationResponse)
        assert (text.text, text.finish_reason, text.usage) == ("Sure.", None, None)
        assert isinstance(call, ToolCallResponse)
        assert call.usage == usage

    def test_minicpm5_markers_are_ordinary_text(self):
        """MiniCPM5 has no tokens for its markers, so they never came as one chunk and its
        calls were always returned as text."""
        from mlx_lm.tool_parsers import minicpm5

        parser = make_mlx_parser(
            minicpm5.tool_call_start, minicpm5.tool_call_end, minicpm5.parse_tool_call
        )
        chunks = ["<", "function", " name", '="', "get", "_weather", '">']
        chunks += ["<", "param", " name", '="', "city", '">', "Paris", "</", "param"]
        chunks += ["></", "function", ">"]
        results = list(parse_tool_calls(_make_responses(chunks), parser, tools=None))

        assert len(results) == 1
        assert isinstance(results[0], ToolCallResponse)
        assert results[0].tool_calls[0].name == "get_weather"
        assert json.loads(results[0].tool_calls[0].arguments) == {"city": "Paris"}
