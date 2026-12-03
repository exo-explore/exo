import pytest

from exo.api.adapters.chat_completions import chat_request_to_text_generation
from exo.api.types import ChatCompletionRequest


@pytest.mark.parametrize(
    ("limits", "expected"),
    [
        ({"max_tokens": 16}, 16),
        ({"max_completion_tokens": 16}, 16),
        ({"max_tokens": 64, "max_completion_tokens": 16}, 16),
        ({}, None),
    ],
)
async def test_output_token_limit(limits: dict[str, int], expected: int | None):
    request = ChatCompletionRequest.model_validate(
        {"model": "m", "messages": [{"role": "user", "content": "Hi"}], **limits}
    )

    params = await chat_request_to_text_generation(request)

    assert params.max_output_tokens == expected
