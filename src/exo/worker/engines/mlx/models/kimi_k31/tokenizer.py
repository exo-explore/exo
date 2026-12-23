"""Kimi K3.1 Pro TikToken tokenizer loader.

Loads ``tiktoken.model`` and ``tokenizer_config.json`` directly via ``tiktoken`` without
executing remote code from the checkpoint, and configures XTML ``think`` markers so EXO's
thinking parser streams reasoning tokens cleanly.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any, cast

import tiktoken
from mlx_lm.tokenizer_utils import TokenizerWrapper
from tiktoken.load import load_tiktoken_bpe

from exo.shared.types.common import ModelId
from exo.worker.engines.mlx.models.kimi_k31.encoding import (
    CLOSE_TOKEN,
    OPEN_TOKEN,
    SEP_TOKEN,
    render_chat,
)

DEFAULT_EOS_TOKEN_IDS: tuple[int, ...] = (163586, 163585)  # <|end_of_msg|>, [EOS]

_NUM_RESERVED_SPECIAL_TOKENS = 256
_TIKTOKEN_MAX_ENCODE_CHARS = 400_000
_MAX_NO_WHITESPACES_CHARS = 25_000

_PAT_STR = "|".join(
    [
        r"""[\p{Han}]+""",
        r"""[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?""",
        r"""[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?""",
        r"""\p{N}{1,3}""",
        r""" ?[^\s\p{L}\p{N}]+[\r\n]*""",
        r"""\s*[\r\n]+""",
        r"""\s+(?!\S)""",
        r"""\s+""",
    ]
)

_THINK_START = f"{OPEN_TOKEN}think{SEP_TOKEN}"
_THINK_END = f"{CLOSE_TOKEN}think{SEP_TOKEN}"


def applies_to(model_id: ModelId) -> bool:
    model_lower = model_id.lower()
    return "kimi-k3.1" in model_lower or "kimi-k31" in model_lower


def _split_whitespaces_or_nonwhitespaces(
    s: str, max_consecutive_slice_len: int
) -> Iterator[str]:
    """Avoid tiktoken panics on >25k consecutive whitespace/non-whitespace characters."""
    if not s:
        return
    current_slice_len = 0
    current_slice_is_space = s[0].isspace()
    slice_start = 0

    for i, ch in enumerate(s):
        is_now_space = ch.isspace()
        if current_slice_is_space ^ is_now_space:
            current_slice_len = 1
            current_slice_is_space = is_now_space
        else:
            current_slice_len += 1
            if current_slice_len > max_consecutive_slice_len:
                yield s[slice_start:i]
                slice_start = i
                current_slice_len = 1
    yield s[slice_start:]


class KimiK31TikToken:
    """Minimal HF-compatible tokenizer backed directly by ``tiktoken.Encoding``."""

    def __init__(self, model_path: Path) -> None:
        vocab_file = model_path / "tiktoken.model"
        if not vocab_file.is_file():
            raise FileNotFoundError(f"Kimi K3.1 vocab file not found: {vocab_file}")

        config_path = model_path / "tokenizer_config.json"
        tok_cfg: dict[str, Any] = (
            cast(dict[str, Any], json.loads(config_path.read_text(encoding="utf-8")))
            if config_path.is_file()
            else {}
        )

        added_decoder = tok_cfg.get("added_tokens_decoder")
        special_tokens_mapping: dict[int, str] = {}
        special_only: list[str] = []
        if isinstance(added_decoder, dict):
            for raw_id, entry in cast(dict[str, object], added_decoder).items():
                token_id = int(raw_id)
                if isinstance(entry, dict):
                    entry_dict = cast(dict[str, object], entry)
                    content = str(entry_dict["content"])
                    special_tokens_mapping[token_id] = content
                    if entry_dict.get("special", True):
                        special_only.append(content)
                elif isinstance(entry, str):
                    special_tokens_mapping[token_id] = entry
                    special_only.append(entry)

        mergeable_ranks = load_tiktoken_bpe(str(vocab_file))
        self._mergeable_ranks: dict[bytes, int] = mergeable_ranks
        num_base_tokens = len(mergeable_ranks)
        self.special_tokens: dict[str, int] = {
            special_tokens_mapping.get(i, f"<|reserved_token_{i}|>"): i
            for i in range(
                num_base_tokens, num_base_tokens + _NUM_RESERVED_SPECIAL_TOKENS
            )
        }
        self._id_to_special: dict[int, str] = {
            v: k for k, v in self.special_tokens.items()
        }

        self.model = tiktoken.Encoding(
            name=vocab_file.name,
            pat_str=_PAT_STR,
            mergeable_ranks=mergeable_ranks,
            special_tokens=self.special_tokens,
        )

        self.vocab_size: int = self.model.n_vocab
        self.bos_token: str = str(tok_cfg.get("bos_token", "[BOS]"))
        self.eos_token: str = str(tok_cfg.get("eos_token", "<|end_of_msg|>"))
        self.unk_token: str = str(tok_cfg.get("unk_token", "[UNK]"))
        self.pad_token: str = str(tok_cfg.get("pad_token", "[PAD]"))

        self.bos_token_id: int | None = self.special_tokens.get(self.bos_token)
        self.eos_token_id: int | None = self.special_tokens.get(self.eos_token)
        self.unk_token_id: int | None = self.special_tokens.get(self.unk_token)
        self.pad_token_id: int | None = self.special_tokens.get(self.pad_token)

        self.all_special_tokens: list[str] = (
            special_only if special_only else list(self.special_tokens.keys())
        )
        self.all_special_ids: list[int] = [
            self.special_tokens[t]
            for t in self.all_special_tokens
            if t in self.special_tokens
        ]
        self._special_id_set: set[int] = set(self.all_special_ids)
        self.chat_template: str | None = None

    def encode(
        self,
        text: str,
        *,
        allow_special_tokens: bool = True,
        **_kwargs: object,
    ) -> list[int]:
        tokens: list[int] = []
        for i in range(0, len(text), _TIKTOKEN_MAX_ENCODE_CHARS):
            chunk = text[i : i + _TIKTOKEN_MAX_ENCODE_CHARS]
            for substr in _split_whitespaces_or_nonwhitespaces(
                chunk, _MAX_NO_WHITESPACES_CHARS
            ):
                if allow_special_tokens:
                    tokens.extend(self.model.encode(substr, allowed_special="all"))
                else:
                    tokens.extend(self.model.encode(substr, disallowed_special=()))
        return tokens

    def decode(
        self,
        token_ids: int | list[int],
        *,
        skip_special_tokens: bool = False,
        **_kwargs: object,
    ) -> str:
        ids = [token_ids] if isinstance(token_ids, int) else list(token_ids)
        if skip_special_tokens:
            ids = [t for t in ids if t not in self._special_id_set]
        return self.model.decode(ids)

    def convert_tokens_to_ids(
        self, tokens: str | list[str]
    ) -> int | list[int]:
        if isinstance(tokens, str):
            if tokens in self.special_tokens:
                return self.special_tokens[tokens]
            encoded = self.encode(tokens, allow_special_tokens=True)
            if len(encoded) == 1:
                return encoded[0]
            return self.unk_token_id if self.unk_token_id is not None else -1
        return [cast(int, self.convert_tokens_to_ids(t)) for t in tokens]

    def convert_ids_to_tokens(
        self, ids: int | list[int]
    ) -> str | list[str]:
        if isinstance(ids, int):
            if ids in self._id_to_special:
                return self._id_to_special[ids]
            return self.model.decode_single_token_bytes(ids).decode(
                "utf-8", errors="replace"
            )
        return [cast(str, self.convert_ids_to_tokens(i)) for i in ids]

    def get_vocab(self) -> dict[str, int]:
        vocab: dict[str, int] = dict(self.special_tokens)
        for token_bytes, idx in self._mergeable_ranks.items():
            vocab[token_bytes.decode("latin-1")] = idx
        return vocab

    def __len__(self) -> int:
        return self.vocab_size

    def apply_chat_template(
        self,
        conversation: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        *,
        add_generation_prompt: bool = True,
        tokenize: bool = False,
        enable_thinking: bool | None = None,
        thinking: bool | None = None,
        thinking_effort: str | None = None,
        tool_choice: str | None = None,
        response_format: object = None,
        **_kwargs: object,
    ) -> str | list[int]:
        """Render XTML via ``render_chat``; mlx-lm's ``TokenizerWrapper`` requires it."""
        resolved = enable_thinking if enable_thinking is not None else thinking
        text = render_chat(
            conversation,
            tools,
            add_generation_prompt=add_generation_prompt,
            thinking=resolved is not False,
            thinking_effort=thinking_effort,
            tool_choice=tool_choice,
            response_format=response_format,
        )
        return self.encode(text) if tokenize else text


class KimiK31TokenizerWrapper(TokenizerWrapper):
    """``TokenizerWrapper`` declaring Kimi K3.1's XTML thinking tags."""

    def __init__(
        self,
        tokenizer: KimiK31TikToken,
        eos_token_ids: list[int] | None,
    ) -> None:
        resolved_eos = (
            list(eos_token_ids)
            if eos_token_ids is not None
            else list(DEFAULT_EOS_TOKEN_IDS)
        )
        super().__init__(tokenizer, eos_token_ids=resolved_eos)
        object.__setattr__(self, "_think_start", _THINK_START)
        object.__setattr__(self, "_think_end", _THINK_END)
        object.__setattr__(
            self, "_think_start_tokens", tokenizer.encode(_THINK_START)
        )
        object.__setattr__(self, "_think_end_tokens", tokenizer.encode(_THINK_END))

    @property
    def has_thinking(self) -> bool:
        return True

    @property
    def think_start(self) -> str | None:
        return cast(str, object.__getattribute__(self, "_think_start"))

    @property
    def think_end(self) -> str | None:
        return cast(str, object.__getattribute__(self, "_think_end"))

    @property
    def think_start_tokens(self) -> list[int] | None:  # pyright: ignore[reportIncompatibleVariableOverride]
        return cast(list[int], object.__getattribute__(self, "_think_start_tokens"))

    @property
    def think_end_tokens(self) -> list[int] | None:  # pyright: ignore[reportIncompatibleVariableOverride]
        return cast(list[int], object.__getattribute__(self, "_think_end_tokens"))


def load_tokenizer(
    model_path: Path, eos_token_ids: list[int] | None
) -> TokenizerWrapper:
    return KimiK31TokenizerWrapper(KimiK31TikToken(model_path), eos_token_ids)
