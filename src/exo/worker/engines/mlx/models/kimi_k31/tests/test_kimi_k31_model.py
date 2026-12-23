from collections import defaultdict
from typing import Any, cast

import mlx.core as mx
import pytest
from mlx_lm.models.cache import KVCache

from exo.worker.engines.mlx.cache import KVPrefixCache, snapshot_ssm_states
from exo.worker.engines.mlx.models.kimi_k31.model import (
    DSACache,
    KimiK31DSAAttention,
    Model,
    ModelArgs,
    PipelineStage,
)
from exo.worker.engines.mlx.models.registry import get_model_classes


def _tiny_config(*, index_topk: int = 4) -> dict[str, Any]:
    return {
        "model_type": "kimi_k31",
        "media_placeholder_token_id": 163605,
        "text_config": {
            "model_type": "kimi_k31",
            "vocab_size": 64,
            "hidden_size": 32,
            "num_hidden_layers": 6,
            "num_attention_heads": 4,
            "num_key_value_heads": 4,
            "intermediate_size": 64,
            "rms_norm_eps": 1e-6,
            "max_position_embeddings": 128,
            "attn_res_block_size": 2,
            "q_lora_rank": 16,
            "kv_lora_rank": 16,
            "qk_nope_head_dim": 8,
            "qk_rope_head_dim": 8,
            "v_head_dim": 8,
            "mla_use_nope": True,
            "mla_use_output_gate": True,
            "num_experts": 4,
            "num_experts_per_token": 2,
            "num_shared_experts": 1,
            "moe_intermediate_size": 16,
            "routed_expert_hidden_size": 16,
            "first_k_dense_replace": 1,
            "linear_attn_config": {
                "kda_layers": [1, 2, 4, 5],
                "num_heads": 4,
                "head_dim": 8,
                "short_conv_kernel_size": 4,
                "gate_lower_bound": -5.0,
                "use_full_rank_gate": True,
            },
            "dsa_config": {
                "dsa_layers": [3, 6],
                "index_topk": index_topk,
                "index_head_dim": 8,
                "index_num_heads": 2,
                "index_rope_dim": 0,
                "index_k_norm_type": "layernorm",
                "index_topk_freq": 1,
            },
        },
    }


def _build_tiny_model(seed: int = 0, *, index_topk: int = 4) -> Model:
    mx.random.seed(seed)
    args = ModelArgs.from_dict(_tiny_config(index_topk=index_topk))
    model = Model(args)
    mx.eval(model.parameters())
    return model


def test_kimi_k31_loads_with_family_model_classes() -> None:
    assert get_model_classes({"model_type": "kimi_k31"}) == (Model, ModelArgs)


def test_prefill_chunked_and_decode_match_and_dsa_cache_trims() -> None:
    model = _build_tiny_model(seed=42, index_topk=4)
    # Layers 2 and 5 (1-based 3 and 6) should be DSA attention.
    assert isinstance(model.layers[2].self_attn, KimiK31DSAAttention)
    assert isinstance(model.layers[5].self_attn, KimiK31DSAAttention)

    tokens = mx.array([[1, 5, 9, 12, 3, 7, 15, 2]], dtype=mx.int32)

    cache_full = model.make_cache()
    assert isinstance(cache_full[2], DSACache)
    assert cache_full[2].empty()
    logits_full = model(tokens, cache=cache_full)
    mx.eval(logits_full)
    assert cache_full[2].offset == 8
    assert cache_full[2].is_trimmable()

    # Chunked prefill (5 + 2) + 1-token decode should match full prefill (DSA topk=4 active at N=8).
    cache_step = model.make_cache()
    _ = model(tokens[:, :5], cache=cache_step)
    _ = model(tokens[:, 5:7], cache=cache_step)
    logits_last = model(tokens[:, 7:8], cache=cache_step)
    mx.eval(logits_last)

    assert mx.allclose(logits_full[:, -1:, :], logits_last, atol=1e-4, rtol=1e-3).item()

    # Verify DSACache trimming rolls back both MLA and indexer key caches.
    trimmed = cache_full[2].trim(2)
    assert trimmed == 2
    assert cache_full[2].offset == 6
    assert cache_full[2].size() == 6


def test_prefix_cache_restores_a_partly_matching_prompt() -> None:
    model = _build_tiny_model(seed=21, index_topk=4)
    first = mx.array([1, 5, 9, 12, 3, 7, 15, 2], dtype=mx.int32)
    # Shares its first 6 tokens with the cached prompt; the nearest snapshot is at 5
    second = mx.array([1, 5, 9, 12, 3, 7, 20, 21, 22], dtype=mx.int32)

    cache = model.make_cache()
    mx.eval(model(first[None, :5], cache=cache))
    snapshot = snapshot_ssm_states(cache)
    mx.eval(model(first[None, 5:], cache=cache))
    prefix_cache = KVPrefixCache(None)
    prefix_cache.add_kv_cache(first, cache, [snapshot])

    restored, remaining, index, is_exact = prefix_cache.get_kv_cache(model, second)
    assert index == 0
    assert not is_exact
    assert remaining.tolist() == second[5:].tolist()
    dsa_cache = restored[2]
    assert isinstance(dsa_cache, DSACache)
    assert [cast(KVCache, dsa_cache[i]).offset for i in range(2)] == [5, 5]

    from_prefix = model(remaining[None], cache=restored)
    from_scratch = model(second[None], cache=model.make_cache())
    mx.eval(from_prefix, from_scratch)
    assert mx.allclose(
        from_scratch[:, 5:, :], from_prefix, atol=1e-4, rtol=1e-3
    ).item()


def test_input_embeddings_matches_token_lookup() -> None:
    model = _build_tiny_model(seed=7)
    tokens = mx.array([[2, 4, 6, 8]], dtype=mx.int32)
    embs = model.language_model.model.embed_tokens(tokens)

    out_tokens = model(tokens)
    out_embs = model(tokens, input_embeddings=embs)
    mx.eval(out_tokens, out_embs)
    assert mx.allclose(out_tokens, out_embs, atol=1e-5, rtol=1e-5).item()


class _FakeGroup:
    def __init__(self, r: int, s: int) -> None:
        self._rank = r
        self._size = s

    def rank(self) -> int:
        return self._rank

    def size(self) -> int:
        return self._size


@pytest.mark.parametrize(
    "splits",
    [
        # Block boundary split (block_size=2): [0,2) and [2,6)
        [(0, 2), (2, 6)],
        # Mid-block uneven 3-stage split (block_size=2): [0,1), [1,3), [3,6)
        [(0, 1), (1, 3), (3, 6)],
    ],
)
def test_heterogeneous_pipeline_matches_single_node(
    monkeypatch: pytest.MonkeyPatch,
    splits: list[tuple[int, int]],
) -> None:
    ref = _build_tiny_model(seed=13, index_topk=4)
    tokens = mx.array([[1, 3, 5, 7, 9, 11]], dtype=mx.int32)
    ref_logits = ref(tokens)
    mx.eval(ref_logits)

    world_size = len(splits)
    stage_models: list[Model] = []
    for r, (start, end) in enumerate(splits):
        m = _build_tiny_model(seed=13, index_topk=4)
        m.set_pipeline_stage(
            PipelineStage(
                group=cast(mx.distributed.Group, _FakeGroup(r, world_size)),
                start=start,
                end=end,
                previous_rank=r - 1 if r > 0 else None,
                next_rank=r + 1 if r < world_size - 1 else None,
                last_rank=world_size - 1,
            )
        )
        stage_models.append(m)

    # Simulate rank-by-rank execution sequentially using an in-memory mailbox.
    mailbox: dict[tuple[int, int], mx.array] = {}
    gathered_outputs: dict[int, mx.array] = defaultdict(lambda: mx.zeros((1, 6, 32)))
    current_rank = 0

    def fake_send(x: mx.array, dst: int, group: Any = None) -> mx.array:
        mailbox[(current_rank, dst)] = x
        return x

    def fake_recv_like(x: mx.array, src: int, group: Any = None) -> mx.array:
        received = mailbox[(src, current_rank)]
        assert received.shape == x.shape
        return received

    def fake_all_gather(x: mx.array, group: Any = None) -> mx.array:
        gathered_outputs[current_rank] = x
        return mx.concatenate([gathered_outputs[i] for i in range(world_size)], axis=0)

    monkeypatch.setattr(mx.distributed, "send", fake_send)
    monkeypatch.setattr(mx.distributed, "recv_like", fake_recv_like)
    monkeypatch.setattr(mx.distributed, "all_gather", fake_all_gather)

    last_logits: mx.array | None = None
    for r, m in enumerate(stage_models):
        current_rank = r
        last_logits = m(tokens)
        mx.eval(last_logits)

    assert last_logits is not None
    assert mx.allclose(ref_logits, last_logits, atol=1e-4, rtol=1e-3).item()
