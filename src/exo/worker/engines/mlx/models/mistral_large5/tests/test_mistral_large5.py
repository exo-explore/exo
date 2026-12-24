"""Small, deterministic tests. No downloads, networking or production weights."""

import mlx.core as mx
import mlx.nn as nn
import pytest
from mlx_lm.models.cache import ArraysCache, CacheList

from exo.shared.models.model_cards import ModelCard, ModelId, ModelTask
from exo.shared.types.backends import Backend
from exo.shared.types.memory import Memory
from exo.shared.types.worker.shards import PipelineShardMetadata
from exo.worker.engines.mlx.auto_parallel import pipeline_auto_parallel
from exo.worker.engines.mlx.models.mistral_large5.model import (
    Model,
    ModelArgs,
    TextArgs,
    delta_product,
)
from exo.worker.engines.mlx.models.registry import (
    architecture_for_model,
    get_model_classes,
)
from exo.worker.engines.mlx.sharding.pipeline import set_pipeline_prefill

_ARGS = TextArgs(
    vocab_size=128,
    hidden_size=64,
    num_hidden_layers=4,
    num_residual_streams=3,
    wide_residual_max_forget=0.1,
    rms_norm_eps=1e-5,
    tie_word_embeddings=False,
    unemb_logits_in_fp32=True,
    layer_types=[
        "linear_attention",
        "full_attention",
        "linear_attention",
        "full_attention",
    ],
    ffn_layer_types=["dense", "moe", "moe", "none"],
    index_topk_pattern=["D", "F", "D", "F"],
    linear_num_key_heads=2,
    linear_num_value_heads=2,
    linear_key_head_dim=32,
    linear_value_head_dim=32,
    linear_conv_kernel_dim=4,
    linear_num_householder=3,
    num_attention_heads=2,
    num_key_value_heads=1,
    head_dim=32,
    v_head_dim=32,
    index_topk=3,
    index_n_heads=2,
    index_head_dim=32,
    indexer_norm_eps=1e-6,
    intermediate_size=128,
    activation_tanh_clamp_scale=16.0,
    n_routed_experts=4,
    num_experts_per_tok=2,
    moe_intermediate_size=128,
    moe_latent_size=64,
    n_shared_experts=1,
    routed_scaling_factor=3.16,
    use_load_balancing_bias=True,
    router_bias_space="score",
    scoring_func="sigmoid",
    norm_topk_prob=True,
)


def _tiny(quantized: bool = False) -> Model:
    mx.random.seed(11)
    model = Model(ModelArgs(model_type="mistral_large5", text_config=_ARGS))
    if quantized:

        def predicate(path: str, _: nn.Module) -> bool | dict[str, int | str]:
            if ".switch_mlp." in path:
                return {"bits": 4, "group_size": 32, "mode": "mxfp4"}
            return path in {
                "language_model.lm_head",
                "language_model.model.embed_tokens",
            }

        nn.quantize(model, group_size=64, bits=8, class_predicate=predicate)
    model.eval()
    return model


def test_registry_and_text_parameters() -> None:
    assert get_model_classes({"model_type": "mistral_large5"}) == (Model, ModelArgs)
    model = _tiny()
    architecture = architecture_for_model(model)
    assert architecture is not None and not architecture.batched_generation
    assert architecture.tensor_parallel is None
    names = [
        "language_model.model.layers.0.self_attn.wqkv_gate.scales",
        "language_model.lm_head.weight",
        "language_model.mtp.layers.0.self_attn.weight",
        "vision_tower.weight",
        "multi_modal_projector.weight",
    ]
    assert list(model.sanitize({key: mx.ones((1,)) for key in names})) == names[:2]


def test_shared_indices_cannot_be_dropped_at_a_boundary() -> None:
    config = _ARGS.model_dump()
    config["index_topk_pattern"] = ["D", "F", "D", "S"]
    with pytest.raises(ValueError, match="independent indexer"):
        ModelArgs.from_dict({"model_type": "mistral_large5", "text_config": config})


def test_delta_product_against_sequential_rank_one_updates() -> None:
    mx.random.seed(3)
    q = mx.random.normal((1, 5, 2, 32))
    k = mx.random.normal((1, 5, 2, 3, 32))
    v = mx.random.normal((1, 5, 2, 3, 16))
    g = mx.random.uniform(shape=(1, 5, 2))
    beta = mx.random.uniform(shape=(1, 5, 2, 3))
    state = mx.random.normal((1, 2, 16, 32))
    output, final = delta_product(q, k, v, g, beta, state)
    expected: list[mx.array] = []
    for token in range(5):
        state = state * g[:, token, :, None, None]
        for step in range(3):
            key = k[:, token, :, step, :]
            key = key / mx.sqrt(mx.sum(key * key, axis=-1, keepdims=True) + 1e-6)
            projected = (state @ key[..., None]).squeeze(-1)
            error = v[:, token, :, step] - projected
            scaled = beta[:, token, :, step, None] * error
            state = state + scaled[..., None] * key[..., None, :]
        query = q[:, token]
        query = query / mx.sqrt(
            32 * (mx.sum(query * query, axis=-1, keepdims=True) + 1e-6)
        )
        expected.append((state @ query[..., None]).squeeze(-1))
    assert mx.allclose(output, mx.stack(expected, axis=1), atol=1e-5)
    assert mx.allclose(final, state, atol=1e-5)


def test_causal_prefill_matches_token_steps_across_sparse_threshold() -> None:
    model = _tiny()
    tokens = mx.array([[2, 57, 8, 4, 89, 32, 15]])
    expected = model(tokens)
    cache = model.make_cache()
    parts = [model(tokens[:, i : i + 1], cache=cache) for i in range(tokens.shape[1])]
    assert mx.allclose(mx.concatenate(parts, axis=1), expected, atol=2e-4, rtol=2e-4)


def _shard(rank: int, quantized: bool) -> Model:
    model = _tiny(quantized)
    card = ModelCard(
        model_id=ModelId("test/mistral-large5"),
        storage_size=Memory.from_mb(1),
        n_layers=4,
        hidden_size=64,
        supports_tensor=False,
        tasks=[ModelTask.TextGeneration],
        backends=[Backend.MlxMetal],
    )
    shard = PipelineShardMetadata(
        model_card=card,
        device_rank=rank,
        world_size=2,
        start_layer=rank * 2,
        end_layer=rank * 2 + 2,
        n_layers=4,
    )
    loader = pipeline_auto_parallel(model, mx.distributed.init(), shard)
    while True:
        try:
            assert next(loader).total == 2
        except StopIteration:
            break
    set_pipeline_prefill(model, True)
    return model


@pytest.mark.parametrize("quantized", [False, True])
def test_pipeline_split_matches_whole_model(
    monkeypatch: pytest.MonkeyPatch, quantized: bool
) -> None:
    """Real EXO slicing, wrappers and caches. Only the wire is replaced."""
    reference = _tiny(quantized)
    cache = reference.make_cache()
    # pipeline_auto_parallel patches __call__ on the class for the worker lifetime.
    monkeypatch.setattr(Model, "__call__", Model.__call__)
    first, last = _shard(0, quantized), _shard(1, quantized)
    assert first.language_model.model.embed_tokens is not None
    assert first.language_model.lm_head is None
    assert last.language_model.model.embed_tokens is None
    assert last.language_model.lm_head is not None
    left, right = first.make_cache(), last.make_cache()
    for local in (left, right):
        assert len(local) == 2
        assert isinstance(local[0], ArraysCache) and isinstance(local[1], CacheList)

    wire: list[mx.array] = []

    def send(
        tensor: mx.array, destination: int, *, group: mx.distributed.Group
    ) -> mx.array:
        assert destination == 1 and tensor.shape[-2:] == (3, 64)
        wire.append(tensor)
        return tensor

    def receive(
        like: mx.array, source: int, *, group: mx.distributed.Group
    ) -> mx.array:
        tensor = wire.pop()
        assert source == 0 and like.shape == tensor.shape and like.dtype == tensor.dtype
        return tensor

    monkeypatch.setattr(mx.distributed, "send", send)
    monkeypatch.setattr(mx.distributed, "recv_like", receive)
    for ids in [[2, 57], [8, 4, 89], [32], [15]]:
        tokens = mx.array([ids])
        expected = reference(tokens, cache=cache)
        first(tokens, cache=left)
        actual = last(tokens, cache=right)
        assert not wire
        assert mx.allclose(actual, expected, atol=1e-5)


def test_ranks_share_only_next_token_logits_during_decode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    group = mx.distributed.init()
    first, last = _tiny(True).language_model, _tiny(True).language_model
    h = mx.random.normal((1, 3, 64))
    expected = last.project(h, prefill=False)[:, -1:]
    first.assign_endpoints(0, 2, group)
    last.assign_endpoints(1, 2, group)
    requests: list[mx.array] = []

    def reduce(tensor: mx.array, *, group: mx.distributed.Group) -> mx.array:
        requests.append(tensor)
        return requests[0]

    monkeypatch.setattr(mx.distributed, "all_sum", reduce)
    last.project(h, prefill=True)
    first.project(h, prefill=True)
    assert not requests
    assert mx.allclose(last.project(h, prefill=False), expected)
    assert mx.allclose(first.project(h, prefill=False), expected)
    assert len(requests) == 2
    assert requests[0].shape == requests[1].shape == (1, 1, 128)
    assert mx.array_equal(requests[1], mx.zeros_like(expected))
