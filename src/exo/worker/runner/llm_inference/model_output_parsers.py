from collections.abc import Generator, Iterator
from typing import Any

from mlx_lm.tokenizer_utils import TokenizerWrapper

from exo.api.types import ToolCallItem
from exo.shared.types.chunks import (
    ErrorChunk,
    GenerationChunk,
    TokenChunk,
    ToolCallChunk,
)
from exo.shared.types.common import ModelId
from exo.shared.types.worker.runner_response import GenerationResponse, ToolCallResponse
from exo.worker.engines.mlx.models.registry import architecture_for_model_class
from exo.worker.engines.mlx.types import Model
from exo.worker.engines.mlx.utils_mlx import (
    detect_thinking_prompt_suffix,
)
from exo.worker.runner.bootstrap import logger
from exo.worker.runner.llm_inference.tool_parsers import (
    ToolParser,
    coerce_tool_calls_to_schemas,
    tool_names,
)


def count_reasoning_tokens(
    responses: Generator[GenerationResponse | ToolCallResponse | None],
) -> Generator[GenerationResponse | ToolCallResponse | None]:
    """Count tokens with is_thinking=True and patch the total into Usage on the final response."""
    reasoning_tokens = 0
    for response in responses:
        if response is None:
            yield None
            continue
        if isinstance(response, GenerationResponse) and response.is_thinking:
            reasoning_tokens += 1
        if response.usage is not None and reasoning_tokens > 0:
            response = response.model_copy(
                update={
                    "usage": response.usage.model_copy(
                        update={
                            "completion_tokens_details": response.usage.completion_tokens_details.model_copy(
                                update={"reasoning_tokens": reasoning_tokens}
                            )
                        }
                    )
                }
            )
        yield response


def apply_all_parsers(
    receiver: Generator[GenerationResponse | None],
    prompt: str,
    tool_parser: ToolParser | None,
    tokenizer: TokenizerWrapper,
    model_type: type[Model],
    model_id: ModelId,
    tools: list[dict[str, Any]] | None,
) -> Iterator[GenerationChunk | None]:
    generator = receiver

    normalized_id = model_id.normalize().lower()
    architecture = architecture_for_model_class(model_type)
    output_parser = None if architecture is None else architecture.output_parser
    if (
        output_parser is not None
        and output_parser.applies_to_model_id(normalized_id)
        and output_parser.applies_to_prompt(prompt)
    ):
        if output_parser.after_thinking_parser and tokenizer.has_thinking:
            generator = parse_thinking_models(
                generator,
                tokenizer.think_start,
                tokenizer.think_end,
                starts_in_thinking=detect_thinking_prompt_suffix(prompt, tokenizer),
            )
        if output_parser.parse_with_tool_names is not None and tools is not None:
            generator = output_parser.parse_with_tool_names(
                generator, tool_names(tools)
            )
        else:
            generator = output_parser.parse(generator)
        if output_parser.coerces_to_tool_schemas and tools:
            generator = coerce_tool_call_responses(generator, tools)
    else:
        if tokenizer.has_thinking:
            generator = parse_thinking_models(
                generator,
                tokenizer.think_start,
                tokenizer.think_end,
                starts_in_thinking=detect_thinking_prompt_suffix(prompt, tokenizer),
            )

        if tool_parser:
            generator = parse_tool_calls(generator, tool_parser, tools)

    generator = count_reasoning_tokens(generator)

    return map(lambda r: map_responses_to_chunks(r, model_id), generator)


def coerce_tool_call_responses(
    responses: Generator[GenerationResponse | ToolCallResponse | None],
    tools: list[dict[str, Any]],
) -> Generator[GenerationResponse | ToolCallResponse | None]:
    for response in responses:
        if isinstance(response, ToolCallResponse):
            response = response.model_copy(
                update={
                    "tool_calls": coerce_tool_calls_to_schemas(
                        response.tool_calls, tools
                    )
                }
            )
        yield response


def map_responses_to_chunks(
    response: GenerationResponse | ToolCallResponse | None, model_id: ModelId
) -> GenerationChunk | None:
    match response:
        case None:
            return None
        case GenerationResponse():
            if response.finish_reason == "error":
                return ErrorChunk(
                    error_message=response.text,
                    model=model_id,
                )
            else:
                finish_reason = response.finish_reason
                assert finish_reason not in (
                    "error",
                    "tool_calls",
                    "function_call",
                )
                return TokenChunk(
                    model=model_id,
                    text=response.text,
                    token_id=response.token,
                    usage=response.usage,
                    finish_reason=finish_reason,
                    stats=response.stats,
                    logprob=response.logprob,
                    top_logprobs=response.top_logprobs,
                    is_thinking=response.is_thinking,
                )
        case ToolCallResponse():
            return ToolCallChunk(
                tool_calls=response.tool_calls,
                model=model_id,
                usage=response.usage,
                stats=response.stats,
            )


def parse_thinking_models(
    responses: Generator[GenerationResponse | None],
    think_start: str | None,
    think_end: str | None,
    starts_in_thinking: bool = True,
) -> Generator[GenerationResponse | None]:
    """Route thinking tokens via is_thinking flag.

    Swallows think tag tokens, sets is_thinking on all others.
    Always yields tokens with finish_reason to avoid hanging the chunk stream.
    """
    is_thinking = starts_in_thinking
    accumulated = ""
    pending_buffer: list[GenerationResponse] = []

    def drain_pending(_is_thinking: bool):
        for buffered in pending_buffer:
            yield buffered.model_copy(update={"is_thinking": _is_thinking})
        pending_buffer.clear()

    for response in responses:
        if response is None:
            yield None
            continue

        accumulated += response.text

        if response.finish_reason is not None:
            yield from drain_pending(is_thinking)
            yield response.model_copy(update={"is_thinking": False})
            continue

        if accumulated == think_start and not is_thinking:
            is_thinking = True
            accumulated = ""
            pending_buffer.clear()
            continue
        if accumulated == think_end and is_thinking:
            is_thinking = False
            accumulated = ""
            pending_buffer.clear()
            continue

        if (think_start and accumulated == think_start[: len(accumulated)]) or (
            think_end and accumulated == think_end[: len(accumulated)]
        ):
            pending_buffer.append(response)
            continue

        accumulated = ""

        yield from drain_pending(is_thinking)
        yield response.model_copy(update={"is_thinking": is_thinking})


def _split_text(
    chunks: list[GenerationResponse], length: int
) -> tuple[list[GenerationResponse], list[GenerationResponse]]:
    """The chunks holding the first ``length`` characters, and the chunks after them. When a
    chunk is cut in two, how generation ended stays with its second part."""
    for index, chunk in enumerate(chunks):
        if length == 0:
            return chunks[:index], chunks[index:]
        if length < len(chunk.text):
            first = chunk.model_copy(
                update={
                    "text": chunk.text[:length],
                    "finish_reason": None,
                    "usage": None,
                    "stats": None,
                }
            )
            second = chunk.model_copy(update={"text": chunk.text[length:]})
            return [*chunks[:index], first], [second, *chunks[index + 1 :]]
        length -= len(chunk.text)
    return chunks, []


def _possible_marker_length(text: str, marker: str) -> int:
    """How many characters at the end of the text could be the start of the marker."""
    for length in range(min(len(text), len(marker) - 1), 0, -1):
        if marker.startswith(text[-length:]):
            return length
    return 0


def isolate_markers(
    responses: Generator[GenerationResponse | None],
    start_marker: str,
    end_marker: str,
) -> Generator[GenerationResponse | None]:
    """Give every tool-call marker a chunk of its own.

    A chunk is whatever text the detokenizer had ready, not a token: a marker can share one
    with the text around it, and a marker the tokenizer has no token for (MiniCPM5's
    ``<function name=``) is spread over several. Only chunks that could be the start of a
    marker are held back, so other text streams as it is written.
    """
    marker, other_marker = start_marker, end_marker
    held: list[GenerationResponse] = []

    for response in responses:
        if response is None:
            yield None
            continue

        held.append(response)
        text = "".join(chunk.text for chunk in held)
        while (marker_index := text.find(marker)) >= 0:
            before, rest = _split_text(held, marker_index)
            marker_chunks, held = _split_text(rest, len(marker))
            yield from before
            yield marker_chunks[-1].model_copy(update={"text": marker})
            text = text[marker_index + len(marker) :]
            marker, other_marker = other_marker, marker

        if response.finish_reason is not None or response.stats is not None:
            settled_length = len(text)
        else:
            settled_length = len(text) - _possible_marker_length(text, marker)
        while held and len(held[0].text) <= settled_length:
            settled_length -= len(held[0].text)
            yield held.pop(0)

    yield from held


def parse_tool_calls(
    responses: Generator[GenerationResponse | None],
    tool_parser: ToolParser,
    tools: list[dict[str, Any]] | None,
) -> Generator[GenerationResponse | ToolCallResponse | None]:
    in_tool_call = False
    tool_call_text_parts: list[str] = []
    accumulated_tool_calls: list[ToolCallItem] = []

    for response in isolate_markers(
        responses, tool_parser.start_parsing, tool_parser.end_parsing
    ):
        if response is None:
            yield None
            continue

        if not in_tool_call and response.text.startswith(tool_parser.start_parsing):
            in_tool_call = True

        if (
            not in_tool_call
            and accumulated_tool_calls
            and (response.stats is not None or response.finish_reason is not None)
        ):
            yield ToolCallResponse(
                tool_calls=accumulated_tool_calls,
                usage=response.usage,
                stats=response.stats,
            )
            accumulated_tool_calls.clear()
            continue

        if not in_tool_call:
            yield response
            continue

        tool_call_text_parts.append(response.text)
        if response.text.endswith(tool_parser.end_parsing):
            # parse the actual tool calls from the tool call text
            combined = "".join(tool_call_text_parts)
            parsed = tool_parser.parse(combined.strip(), tools=tools)
            logger.info(f"parsed {tool_call_text_parts=} into {parsed=}")
            in_tool_call = False
            tool_call_text_parts = []

            if parsed is None:
                # What the model wrote isn't a tool call we can read: give it back as text, as
                # other OpenAI-compatible servers do, rather than failing the request
                logger.warning(f"tool call parsing failed for text {combined}")
                yield response.model_copy(update={"text": combined, "token": 0})
                continue

            accumulated_tool_calls.extend(parsed)
            if accumulated_tool_calls and (
                response.finish_reason is not None or response.stats is not None
            ):
                yield ToolCallResponse(
                    tool_calls=accumulated_tool_calls,
                    usage=response.usage,
                    stats=response.stats,
                )
                accumulated_tool_calls.clear()
            continue

        if response.finish_reason is not None:
            logger.info(
                "tool call parsing interrupted, yield partial tool call as text"
            )
            response = response.model_copy(
                update={"text": "".join(tool_call_text_parts), "token": 0}
            )
            yield response

    if not accumulated_tool_calls:
        logger.warning("Tool calls should have all been emitted but were not")
