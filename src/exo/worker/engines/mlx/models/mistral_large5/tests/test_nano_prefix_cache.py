"""Recurrent snapshots and token replay across Nano generation requests."""

from typing import cast

import mlx.core as mx
import pytest
from mlx_lm.tokenizer_utils import TokenizerWrapper

from exo.shared.types.common import ModelId
from exo.shared.types.text_generation import (
    InputMessage,
    InputMessageContent,
    TextGenerationTaskParams,
)
from exo.worker.engines.mlx import cache
from exo.worker.engines.mlx.generator.generate import mlx_generate
from exo.worker.engines.mlx.models.mistral_large5.tests.test_mistral_large5 import (
    tiny_model,
)
from exo.worker.engines.mlx.sharding.pipeline import PipelineLastLayer
from exo.worker.engines.mlx.types import Model


class _Characters:
    eos_token_id = None
    chat_template = None

    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
        return list(map(ord, text))

    def decode(self, tokens: list[int]) -> str:
        return "".join(map(chr, tokens))

    def get_vocab(self) -> dict[str, int]:
        return {chr(i): i for i in range(128)}

    def apply_chat_template(self) -> str:
        raise AssertionError("The generation test passes a rendered prompt")


class _PrefixCache(cache.KVPrefixCache):
    def positions(self) -> list[list[int]]:
        return [[s.token_count for s in row or []] for row in self._snapshots]

    def retained_bytes(self) -> int:
        return sum(self._entry_bytes)


@pytest.fixture
def model(monkeypatch: pytest.MonkeyPatch) -> Model:
    monkeypatch.setattr(cache, "get_memory_used_percentage", lambda: 0.1)
    # Exercise pipeline prefill with both endpoints on this process.
    tiny = tiny_model()
    worker = cast(Model, cast(object, tiny))
    worker.layers[-1] = PipelineLastLayer(
        worker.layers[-1], 0, 1, mx.distributed.init()
    )
    return worker


def _generate(
    model: Model, length: int, prefix: _PrefixCache | None
) -> tuple[list[int], int]:
    task = TextGenerationTaskParams(
        model=ModelId("test/mistral-large5"),
        input=[InputMessage(role="user", content=InputMessageContent("test"))],
        max_output_tokens=2,
        temperature=0.0,
    )
    result = list(
        mlx_generate(
            model,
            TokenizerWrapper(_Characters()),
            task,
            "a" * length,
            prefix,
            mx.distributed.init(),
        )
    )
    usage = result[-1].usage
    assert usage is not None
    return [item.token for item in result], usage.prompt_tokens_details.cached_tokens


def test_repeat_and_extend_replace_the_rollback_snapshot(model: Model) -> None:
    prefix = _PrefixCache(None)
    tokens, hits = _generate(model, 1100, prefix)
    assert hits == 0
    size = prefix.retained_bytes()
    for _ in range(3):
        assert _generate(model, 1100, prefix) == (tokens, 1098)
        assert prefix.positions() == [[1098]]
        assert prefix.retained_bytes() == size

    expected, _ = _generate(model, 1105, None)
    assert _generate(model, 1105, prefix) == (expected, 1098)
    assert prefix.positions() == [[1103]]


def test_shorter_prompt_still_leaves_tokens_for_decode(model: Model) -> None:
    prefix = _PrefixCache(None)
    _generate(model, 34, prefix)
    expected, _ = _generate(model, 32, None)
    assert _generate(model, 32, prefix) == (expected, 0)
    # Skip the longer entry's unusable snapshot on the next request, too.
    assert _generate(model, 32, prefix) == (expected, 30)


def test_growth_over_budget_does_not_retain_an_oversized_entry(
    model: Model, monkeypatch: pytest.MonkeyPatch
) -> None:
    prefix = _PrefixCache(None)
    _generate(model, 1100, prefix)
    monkeypatch.setattr(cache, "_MAX_BYTES", prefix.retained_bytes())
    _, hits = _generate(model, 1400, prefix)
    assert hits == 1098
    assert not prefix.caches
    assert prefix.retained_bytes() == 0


def test_cold_oversized_entry_is_not_retained(
    model: Model, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cache, "_MAX_BYTES", 1)
    prefix = _PrefixCache(None)
    for _ in range(2):
        assert _generate(model, 24, prefix)[1] == 0
        assert not prefix.caches


@pytest.mark.parametrize("length", [1, 2])
def test_no_usable_snapshot_does_not_create_an_entry(model: Model, length: int) -> None:
    prefix = _PrefixCache(None)
    expected = _generate(model, length, None)
    for _ in range(2):
        assert _generate(model, length, prefix) == expected
        assert not prefix.caches


@pytest.mark.parametrize("local_limit", [0, 8])
def test_one_rank_over_its_limit_prevents_both_from_admitting(
    model: Model, monkeypatch: pytest.MonkeyPatch, local_limit: int
) -> None:
    group = mx.distributed.init()
    prefix = _PrefixCache(group)
    monkeypatch.setattr(cache, "_MAX_ENTRIES", local_limit)
    votes: list[float] = []

    def gather(tensor: mx.array, *, group: mx.distributed.Group) -> mx.array:
        if tensor.shape != (2,):
            return tensor  # Single-process pipeline's hidden activations.
        vote = float(tensor[1].item())
        votes.append(vote)
        return mx.concatenate([tensor, mx.array([0.1, 1.0 - vote])])

    monkeypatch.setattr(mx.distributed, "all_gather", gather)
    _generate(model, 24, prefix)
    assert votes == [float(local_limit == 0)]
    assert not prefix.caches


def test_single_device_keeps_its_existing_snapshot_policy(model: Model) -> None:
    unsharded = cast(Model, cast(object, tiny_model()))
    prefix = _PrefixCache(None)
    _generate(unsharded, 24, prefix)
    assert prefix.positions() == [[0, 22]]
