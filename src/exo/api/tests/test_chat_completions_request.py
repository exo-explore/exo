"""Tests for converting a /v1/chat/completions request into task params."""

from typing import Any

from exo.api.adapters.chat_completions import chat_request_to_text_generation
from exo.api.types import ChatCompletionRequest

_IMAGE_URL = "data:image/png;base64,iVBORw0KGgo="


def _request(content: Any) -> ChatCompletionRequest:  # pyright: ignore[reportAny]
    return ChatCompletionRequest.model_validate(
        {"model": "test-model", "messages": [{"role": "user", "content": content}]}
    )


async def test_single_image_part_as_content_is_accepted():
    request = _request({"type": "image_url", "image_url": {"url": _IMAGE_URL}})

    params = await chat_request_to_text_generation(request)

    assert params.images == ["iVBORw0KGgo="]
    assert params.chat_template_messages == [
        {"role": "user", "content": [{"type": "image"}]}
    ]


async def test_single_image_part_matches_a_list_of_one():
    single = await chat_request_to_text_generation(
        _request({"type": "image_url", "image_url": {"url": _IMAGE_URL}})
    )
    listed = await chat_request_to_text_generation(
        _request([{"type": "image_url", "image_url": {"url": _IMAGE_URL}}])
    )

    assert single.images == listed.images
    assert single.chat_template_messages == listed.chat_template_messages


async def test_image_and_text_parts_keep_their_order():
    request = _request(
        [
            {"type": "text", "text": "what is this?"},
            {"type": "image_url", "image_url": {"url": _IMAGE_URL}},
        ]
    )

    params = await chat_request_to_text_generation(request)

    assert params.images == ["iVBORw0KGgo="]
    assert params.chat_template_messages == [
        {
            "role": "user",
            "content": [{"type": "text", "text": "what is this?"}, {"type": "image"}],
        }
    ]
