"""Kimi K3.1's TikToken tokenizer works inside mlx-lm's ``TokenizerWrapper``."""

import base64
import json
from pathlib import Path

import pytest

from exo.worker.engines.mlx.models.kimi_k31.encoding import render_chat
from exo.worker.engines.mlx.models.kimi_k31.tokenizer import (
    KimiK31TikToken,
    load_tokenizer,
)

_SPECIAL_TOKENS = (
    "[BOS]",
    "[EOS]",
    "[UNK]",
    "[PAD]",
    "<|open|>",
    "<|close|>",
    "<|sep|>",
    "<|end_of_msg|>",
)

_MESSAGES = [
    {"role": "system", "content": "You are helpful."},
    {"role": "user", "content": "Hi!"},
]


@pytest.fixture
def model_path(tmp_path: Path) -> Path:
    lines = [f"{base64.b64encode(bytes([i])).decode()} {i}" for i in range(256)]
    (tmp_path / "tiktoken.model").write_text("\n".join(lines) + "\n")
    config = {
        "added_tokens_decoder": {
            str(256 + i): {"content": token, "special": True}
            for i, token in enumerate(_SPECIAL_TOKENS)
        },
        "bos_token": "[BOS]",
        "eos_token": "<|end_of_msg|>",
        "unk_token": "[UNK]",
        "pad_token": "[PAD]",
    }
    (tmp_path / "tokenizer_config.json").write_text(json.dumps(config))
    return tmp_path


def test_apply_chat_template_renders_xtml(model_path: Path) -> None:
    tokenizer = KimiK31TikToken(model_path)
    assert tokenizer.apply_chat_template(_MESSAGES) == render_chat(_MESSAGES)
    assert tokenizer.apply_chat_template(
        _MESSAGES, enable_thinking=False
    ) == render_chat(_MESSAGES, thinking=False)
    assert tokenizer.apply_chat_template(_MESSAGES, tokenize=True) == (
        tokenizer.encode(render_chat(_MESSAGES))
    )


def test_wraps_in_mlx_lm_tokenizer_wrapper(model_path: Path) -> None:
    wrapper = load_tokenizer(model_path, None)
    assert wrapper.has_chat_template
    assert wrapper.has_thinking
    assert wrapper.think_start == "<|open|>think<|sep|>"
    assert wrapper.think_end == "<|close|>think<|sep|>"
    text = wrapper.apply_chat_template(  # pyright: ignore[reportUnknownMemberType]
        _MESSAGES, tokenize=False, enable_thinking=False
    )
    assert text == render_chat(_MESSAGES, thinking=False)


def test_wrapper_is_truthy_and_has_a_length(model_path: Path) -> None:
    wrapper = load_tokenizer(model_path, None)
    assert len(wrapper) == 256 + 256
    assert wrapper
