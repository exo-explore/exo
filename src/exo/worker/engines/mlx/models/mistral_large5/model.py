"""Mistral Large 5 text decoder for the mlx-community NemoChonk Nano layout.

Architecture and checkpoint reference (2026-12-24):
https://github.com/jundot/omlx/tree/9e7ef0703f902d0bbcdd5e61f707aef590cc9359/omlx/patches/mistral_large5
Copyright 2025 oMLX contributors. Licensed under the Apache License, Version 2.0
(https://www.apache.org/licenses/LICENSE-2.0), provided AS IS without warranties.

This reimplementation uses mlx-lm's gated delta primitives on a sequence of
Householder updates and regular MLX operations for sparse attention, routing
and wide residuals. No custom kernels, oMLX dependency, MTP, vision or offload.
The checkpoint's fully qualified names are retained for mixed quantization.
Each layer consumes and returns the full residual tensor, so exo's pipeline
can split at a mixed-layer boundary and build caches from just its local layers.
"""

import math
from collections.abc import Sequence
from typing import Literal, cast

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.cache import ArraysCache, CacheList, KVCache
from mlx_lm.models.gated_delta import compute_g, gated_delta_kernel, gated_delta_ops
from mlx_lm.models.switch_layers import SwitchLinear
from pydantic import BaseModel, ConfigDict


class TextArgs(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True)

    vocab_size: int
    hidden_size: int
    num_hidden_layers: int
    num_residual_streams: int
    wide_residual_max_forget: float
    rms_norm_eps: float
    tie_word_embeddings: Literal[False]
    unemb_logits_in_fp32: bool
    layer_types: list[Literal["linear_attention", "full_attention"]]
    ffn_layer_types: list[Literal["none", "dense", "moe"]]
    index_topk_pattern: list[str]

    linear_num_key_heads: int
    linear_num_value_heads: int
    linear_key_head_dim: int
    linear_value_head_dim: int
    linear_conv_kernel_dim: int
    linear_num_householder: int
    linear_decay_lower_bound: None = None

    num_attention_heads: int
    num_key_value_heads: Literal[1]
    head_dim: int
    v_head_dim: int
    index_topk: int
    index_n_heads: int
    index_head_dim: int
    indexer_norm_eps: float

    intermediate_size: int
    activation_tanh_clamp_scale: float
    n_routed_experts: int
    num_experts_per_tok: int
    moe_intermediate_size: int
    moe_latent_size: int
    n_shared_experts: int
    routed_scaling_factor: float
    use_load_balancing_bias: Literal[True]
    router_bias_space: Literal["score"]
    scoring_func: Literal["sigmoid"]
    norm_topk_prob: Literal[True]

    def model_post_init(self, _context: object) -> None:
        if (
            len(self.layer_types) != self.num_hidden_layers
            or len(self.ffn_layer_types) != self.num_hidden_layers
        ):
            raise ValueError("Expected a mixer and FFN type for each decoder layer")
        # Other layouts can reuse a previous layer's indices across a shard
        # boundary. Dropping those indices would silently change attention.
        if self.index_topk_pattern != [
            "F" if mixer == "full_attention" else "D" for mixer in self.layer_types
        ]:
            raise ValueError("Each full attention layer needs an independent indexer")
        if self.linear_num_key_heads != self.linear_num_value_heads:
            raise ValueError("Expected equal GDP key and value head counts")
        if self.linear_num_householder < 1 or self.linear_conv_kernel_dim < 2:
            raise ValueError("Invalid GDP recurrence or convolution dimensions")


class ModelArgs(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True)

    model_type: Literal["mistral_large5"]
    text_config: TextArgs

    @classmethod
    def from_dict(cls, params: dict[str, object]) -> "ModelArgs":
        return cls.model_validate(params)


type Cache = ArraysCache | CacheList


def _unit(x: mx.array) -> mx.array:
    x = x.astype(mx.float32)
    return x * mx.rsqrt(mx.sum(x * x, axis=-1, keepdims=True) + 1e-6)


def delta_product(
    queries: mx.array,
    keys: mx.array,
    values: mx.array,
    decay: mx.array,
    beta: mx.array,
    state: mx.array | None,
) -> tuple[mx.array, mx.array]:
    """One decay and several rank-one updates per token, then one query.

    Flatten (token, reflection) into the time axis of mlx-lm's delta rule.
    Only the first reflection of each token decays the state. Only the last
    one's output is used. All state updates and normalizations are in fp32.
    """
    batch, length, heads, steps, width = keys.shape

    def interleave(x: mx.array) -> mx.array:
        return x.swapaxes(2, 3).reshape(batch, length * steps, heads, *x.shape[4:])

    gates = mx.concatenate(
        [decay[..., None], mx.ones((batch, length, heads, steps - 1))], axis=-1
    )
    if state is None:
        state = mx.zeros((batch, heads, values.shape[-1], width), dtype=mx.float32)
    use_metal = (
        mx.default_device() == mx.gpu and mx.metal.is_available() and width % 32 == 0
    )
    update = gated_delta_kernel if use_metal else gated_delta_ops
    outputs, state = update(
        mx.repeat(_unit(queries) / math.sqrt(width), steps, axis=1),
        interleave(_unit(keys)),
        interleave(values.astype(mx.float32)),
        interleave(gates),
        interleave(beta),
        state,
    )
    return outputs[:, steps - 1 :: steps].astype(queries.dtype), state


class GatedNorm(nn.Module):
    def __init__(self, output_size: int, group_size: int, eps: float) -> None:
        super().__init__()
        self.weight = mx.ones((output_size,))
        self.group_size = group_size
        self.eps = eps

    def __call__(self, x: mx.array, gate: mx.array) -> mx.array:
        gated = x.astype(mx.float32) * nn.silu(gate.astype(mx.float32))
        groups = gated.reshape(-1, self.group_size)
        normed = mx.fast.rms_norm(groups, None, self.eps).reshape(*x.shape)
        return (normed * self.weight).astype(x.dtype)


class DeltaProductAttention(nn.Module):
    def __init__(self, args: TextArgs) -> None:
        super().__init__()
        self.heads = args.linear_num_key_heads
        self.steps = args.linear_num_householder
        self.key_dim = args.linear_key_head_dim
        self.value_dim = args.linear_value_head_dim
        self.history = args.linear_conv_kernel_dim - 1
        self.query_size = self.heads * self.key_dim
        self.output_size = self.heads * self.value_dim
        self.conv_size = self.query_size + self.steps * (
            self.query_size + self.output_size
        )
        self.wqkv_gate = nn.Linear(
            args.hidden_size, self.conv_size + self.output_size, bias=False
        )
        self.w_decay_beta = nn.Linear(
            args.hidden_size, self.heads * (1 + self.steps), bias=False
        )
        self.conv1d = nn.Conv1d(
            self.conv_size,
            self.conv_size,
            args.linear_conv_kernel_dim,
            groups=self.conv_size,
            bias=False,
        )
        self.A_log = mx.zeros((self.heads,))
        self.dt_bias = mx.zeros((self.heads,))
        self.o_norm = GatedNorm(self.output_size, self.value_dim, args.rms_norm_eps)
        self.o_proj = nn.Linear(self.output_size, args.hidden_size, bias=False)

    def __call__(self, x: mx.array, cache: Cache | None) -> mx.array:
        if cache is not None and not isinstance(cache, ArraysCache):
            raise ValueError("Expected recurrent cache for GDP")
        batch, length, _ = x.shape
        shape = (batch, length, self.heads)
        mixed, gate = mx.split(self.wqkv_gate(x), [self.conv_size], axis=-1)
        past, state = cache.cache if cache is not None else (None, None)
        if past is None:
            past = mx.zeros((batch, self.history, self.conv_size), dtype=x.dtype)
        joined = mx.concatenate([past, mixed], axis=1)
        mixed = nn.silu(self.conv1d(joined))
        query, key, value = mx.split(
            mixed, [self.query_size, self.query_size * (1 + self.steps)], axis=-1
        )
        decay, beta = mx.split(
            self.w_decay_beta(x).astype(mx.float32), [self.heads], axis=-1
        )
        output, state = delta_product(
            query.reshape(*shape, self.key_dim),
            key.reshape(*shape, self.steps, self.key_dim),
            value.reshape(*shape, self.steps, self.value_dim),
            compute_g(self.A_log, decay, self.dt_bias.astype(mx.float32)),
            mx.sigmoid(beta.reshape(*shape, self.steps)),
            state,
        )
        if cache is not None:
            cache[0] = mx.contiguous(joined[:, -self.history :])
            cache[1] = state
            cache.advance(length)
        return self.o_proj(self.o_norm(output.reshape(*gate.shape), gate))


class Indexer(nn.Module):
    def __init__(self, args: TextArgs) -> None:
        super().__init__()
        self.heads = args.index_n_heads
        self.dim = args.index_head_dim
        self.top_k = args.index_topk
        self.q_input_norm = nn.LayerNorm(args.hidden_size, eps=args.indexer_norm_eps)
        self.wq_b = nn.Linear(args.hidden_size, self.heads * self.dim, bias=False)
        self.wk = nn.Linear(args.hidden_size, self.dim, bias=False)
        self.k_norm = nn.LayerNorm(self.dim, eps=args.indexer_norm_eps)
        self.weights_proj = nn.Linear(args.hidden_size, self.heads, bias=False)

    def select(self, x: mx.array, cache: KVCache | None) -> mx.array | None:
        batch, length, _ = x.shape
        keys = self.k_norm(self.wk(x))[:, None]
        if cache is not None:
            keys, _ = cache.update_and_fetch(
                keys, mx.zeros((batch, 1, length, 0), dtype=keys.dtype)
            )
        total = keys.shape[2]
        if total <= self.top_k:
            return None

        queries = self.wq_b(self.q_input_norm(x)).reshape(
            batch, length, self.heads, self.dim
        )
        weights = self.weights_proj(x).astype(mx.float32) / math.sqrt(
            self.heads * self.dim
        )
        # Bound the temporary [batch, heads, chunk, total] score matrix on long prompts.
        chunk = max(1, (1 << 23) // (batch * self.heads * total))
        selected: list[mx.array] = []
        for start in range(0, length, chunk):
            stop = min(start + chunk, length)
            dots = queries[:, start:stop].swapaxes(1, 2) @ keys.swapaxes(-1, -2)
            scores = (
                nn.relu(dots.astype(mx.float32))
                * weights[:, start:stop].swapaxes(1, 2)[..., None]
            ).sum(axis=1)
            end = mx.arange(total - length + start, total - length + stop)
            scores = mx.where(mx.arange(total) <= end[:, None], scores, -mx.inf)
            indices = mx.argpartition(-scores, kth=self.top_k - 1, axis=-1)[
                ..., : self.top_k
            ]
            selected.append(mx.contiguous(indices))
            if stop < length:
                mx.eval(selected[-1])
        return selected[0] if len(selected) == 1 else mx.concatenate(selected, axis=1)


class SparseAttention(nn.Module):
    def __init__(self, args: TextArgs) -> None:
        super().__init__()
        self.heads = args.num_attention_heads
        self.dim = args.head_dim
        self.query_size = self.heads * self.dim
        self.output_size = self.heads * args.v_head_dim
        self.scale = 1 / math.sqrt(self.dim)
        self.qkv_proj = nn.Linear(
            args.hidden_size, self.query_size + self.dim + args.v_head_dim, bias=False
        )
        self.o_proj = nn.Linear(self.output_size, args.hidden_size, bias=False)
        self.indexer = Indexer(args)

    def _selected_attention(
        self, queries: mx.array, keys: mx.array, values: mx.array, indices: mx.array
    ) -> mx.array:
        batch, length, _ = indices.shape
        batch_ids = mx.arange(batch)[:, None, None]
        # Each query needs its own selected KV rows. Avoid a full prefill's
        # [tokens, top_k, head_dim] gather, which alone can exceed a shard's RAM.
        outputs: list[mx.array] = []
        for start in range(0, length, 16):
            stop = min(start + 16, length)
            rows = indices[:, start:stop]
            local_keys = keys[:, 0][batch_ids, rows]
            local_values = values[:, 0][batch_ids, rows]
            q = queries[:, :, start:stop].swapaxes(1, 2)
            scores = (q @ local_keys.swapaxes(-1, -2)).astype(mx.float32) * self.scale
            # Near the threshold there can be fewer than top_k causal entries.
            offset = keys.shape[2] - length + start
            valid = rows <= mx.arange(offset, offset + stop - start)[:, None]
            weights = mx.softmax(
                mx.where(valid[:, :, None, :], scores, -mx.inf), axis=-1
            )
            outputs.append(weights.astype(local_values.dtype) @ local_values)
            if stop < length:
                mx.eval(outputs[-1])
        return outputs[0] if len(outputs) == 1 else mx.concatenate(outputs, axis=1)

    def __call__(self, x: mx.array, cache: Cache | None) -> mx.array:
        if cache is not None and not isinstance(cache, CacheList):
            raise ValueError("Expected attention and indexer KV caches")
        batch, length, _ = x.shape
        query, keys, values = mx.split(
            self.qkv_proj(x), [self.query_size, self.query_size + self.dim], axis=-1
        )
        query = query.reshape(batch, length, self.heads, self.dim).swapaxes(1, 2)
        keys, values = keys[:, None], values[:, None]
        if cache is not None:
            attention_cache = cast(KVCache, cache[0])
            keys, values = attention_cache.update_and_fetch(keys, values)
        indices = self.indexer.select(
            x, cast(KVCache, cache[1]) if cache is not None else None
        )
        if indices is None:
            output = mx.fast.scaled_dot_product_attention(
                query,
                keys,
                values,
                scale=self.scale,
                mask="causal" if length > 1 else None,
            ).swapaxes(1, 2)
        else:
            output = self._selected_attention(query, keys, values, indices)
        return self.o_proj(output.reshape(batch, length, self.output_size))


class Readout(nn.Module):
    def __init__(self, args: TextArgs) -> None:
        super().__init__()
        self.read_logit = mx.zeros((args.num_residual_streams,))

    def __call__(self, streams: mx.array, norm: nn.RMSNorm) -> mx.array:
        weight = mx.sigmoid(self.read_logit.astype(mx.float32)).astype(streams.dtype)
        mixed = mx.sum(streams.astype(mx.float32) * weight[:, None], axis=-2)
        return norm(mixed.astype(streams.dtype))


class Residual(Readout):
    def __init__(self, args: TextArgs) -> None:
        super().__init__(args)
        self.retention_logit = mx.zeros((args.num_residual_streams,))
        self.write_logit = mx.zeros((args.num_residual_streams,))
        self.max_forget = args.wide_residual_max_forget

    def write(self, streams: mx.array, update: mx.array) -> mx.array:
        retain = 1 - self.max_forget * mx.sigmoid(
            -self.retention_logit.astype(mx.float32)
        )
        write = 2 * mx.sigmoid(self.write_logit.astype(mx.float32))
        return (
            streams * retain[:, None] + update[..., None, :] * write[:, None]
        ).astype(streams.dtype)


def _activation(x: mx.array, scale: float) -> mx.array:
    clamped = (scale * mx.tanh(x.astype(mx.float32) / scale)).astype(x.dtype)
    return mx.square(nn.relu(clamped))


class FeedForward(nn.Module):
    def __init__(self, args: TextArgs, size: int) -> None:
        super().__init__()
        self.w1 = nn.Linear(args.hidden_size, size, bias=False)
        self.w2 = nn.Linear(size, args.hidden_size, bias=False)
        self.scale = args.activation_tanh_clamp_scale

    def __call__(self, x: mx.array) -> mx.array:
        return self.w2(_activation(self.w1(x), self.scale))


class RoutedExperts(nn.Module):
    def __init__(self, args: TextArgs) -> None:
        super().__init__()
        size, width = args.moe_latent_size, args.moe_intermediate_size
        self.w1 = SwitchLinear(size, width, args.n_routed_experts, bias=False)
        self.w2 = SwitchLinear(width, size, args.n_routed_experts, bias=False)
        self.scale = args.activation_tanh_clamp_scale

    def __call__(self, x: mx.array, experts: mx.array) -> mx.array:
        projected = cast(mx.array, self.w1(x[..., None, None, :], experts))
        routed = cast(mx.array, self.w2(_activation(projected, self.scale), experts))
        return routed.squeeze(-2)


class LatentExperts(nn.Module):
    """Routes use a shortcut from before the mixer. The shared FFN runs after it."""

    def __init__(self, args: TextArgs) -> None:
        super().__init__()
        size, latent = args.hidden_size, args.moe_latent_size
        self.top_k = args.num_experts_per_tok
        self.scale = args.routed_scaling_factor
        self.gate = nn.Linear(size, args.n_routed_experts, bias=False)
        self.router_biases = mx.zeros((args.n_routed_experts,))
        self.shortcut_norm = nn.RMSNorm(size, eps=args.rms_norm_eps)
        self.shortcut_wide_residual = Readout(args)
        self.routed_expert_down_proj = nn.Linear(size, latent, bias=False)
        self.routed_expert_norm = nn.RMSNorm(latent, eps=args.rms_norm_eps)
        self.routed_expert_up_proj = nn.Linear(latent, size, bias=False)
        self.switch_mlp = RoutedExperts(args)
        self.shared_experts = FeedForward(
            args, args.moe_intermediate_size * args.n_shared_experts
        )

    def __call__(self, x: mx.array, original: mx.array) -> mx.array:
        shortcut = self.shortcut_wide_residual(original, self.shortcut_norm)
        scores = mx.sigmoid(self.gate(shortcut).astype(mx.float32))
        # Load-balancing bias affects expert selection only.
        indices = mx.argpartition(
            -(scores + self.router_biases), kth=self.top_k - 1, axis=-1
        )[..., : self.top_k]
        weights = mx.take_along_axis(scores, indices, axis=-1)
        weights = (
            weights
            / mx.maximum(weights.sum(axis=-1, keepdims=True), 1e-20)
            * self.scale
        )
        outputs = self.switch_mlp(self.routed_expert_down_proj(shortcut), indices)
        routed = mx.sum(outputs * weights[..., None].astype(outputs.dtype), axis=-2)
        return self.shared_experts(x) + self.routed_expert_up_proj(
            self.routed_expert_norm(routed)
        )


class DecoderLayer(nn.Module):
    def __init__(self, args: TextArgs, index: int) -> None:
        super().__init__()
        self.is_linear_attention = args.layer_types[index] == "linear_attention"
        self.input_layernorm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.attention_wide_residual = Residual(args)
        self.self_attn = (
            DeltaProductAttention(args)
            if self.is_linear_attention
            else SparseAttention(args)
        )
        self.mlp: LatentExperts | FeedForward | None = None
        kind = args.ffn_layer_types[index]
        if kind != "none":
            self.ffn_wide_residual = Residual(args)
            self.post_attention_layernorm = nn.RMSNorm(
                args.hidden_size, eps=args.rms_norm_eps
            )
            self.mlp = (
                LatentExperts(args)
                if kind == "moe"
                else FeedForward(args, args.intermediate_size)
            )

    def __call__(self, streams: mx.array, cache: Cache | None = None) -> mx.array:
        original = streams
        x = self.attention_wide_residual(streams, self.input_layernorm)
        streams = self.attention_wide_residual.write(streams, self.self_attn(x, cache))
        if self.mlp is not None:
            x = self.ffn_wide_residual(streams, self.post_attention_layernorm)
            update = (
                self.mlp(x, original)
                if isinstance(self.mlp, LatentExperts)
                else self.mlp(x)
            )
            streams = self.ffn_wide_residual.write(streams, update)
        return streams


class Decoder(nn.Module):
    def __init__(self, args: TextArgs, indices: range) -> None:
        super().__init__()
        self.embed_tokens: nn.Embedding | None = (
            nn.Embedding(args.vocab_size, args.hidden_size)
            if indices.start == 0
            else None
        )
        self.hidden_size = args.hidden_size
        self.receive_dtype = mx.float32
        self.num_streams = args.num_residual_streams
        self.layers = [DecoderLayer(args, i) for i in indices]
        self.norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.wide_residual_readout = Readout(args)

    def embed(self, inputs: mx.array) -> mx.array:
        if self.embed_tokens is None:
            # PipelineFirstLayer only needs a shape and dtype for recv_like.
            return mx.zeros((*inputs.shape, self.hidden_size), dtype=self.receive_dtype)
        return self.embed_tokens(inputs)

    def __call__(
        self,
        inputs: mx.array,
        cache: Sequence[Cache | None] | None = None,
        input_embeddings: mx.array | None = None,
    ) -> mx.array:
        h = self.embed(inputs) if input_embeddings is None else input_embeddings
        streams = mx.broadcast_to(
            h[:, :, None, :], (*h.shape[:2], self.num_streams, h.shape[-1])
        )
        caches = cache if cache is not None else [None] * len(self.layers)
        for layer, entry in zip(self.layers, caches, strict=True):
            streams = layer(streams, cache=entry)
        return self.wide_residual_readout(streams, self.norm)


class LanguageModel(nn.Module):
    def __init__(self, args: TextArgs, indices: range) -> None:
        super().__init__()
        self.model = Decoder(args, indices)
        self.lm_head: nn.Linear | None = (
            nn.Linear(args.hidden_size, args.vocab_size, bias=False)
            if indices.stop == args.num_hidden_layers
            else None
        )
        self.vocab_size = args.vocab_size
        self.pipeline_group: mx.distributed.Group | None = None
        self.unemb_logits_in_fp32 = args.unemb_logits_in_fp32

    def assign_endpoints(
        self, rank: int, size: int, group: mx.distributed.Group | None
    ) -> None:
        """Keep the untied embedding on the first stage and head on the last."""
        if size < 1 or not 0 <= rank < size:
            raise ValueError("Invalid pipeline rank")
        if rank == 0 and self.model.embed_tokens is None:
            raise ValueError("First stage is missing its embedding")
        if rank == size - 1 and self.lm_head is None:
            raise ValueError("Final stage is missing its output head")
        if size == 1:
            return
        if rank != 0 and self.model.embed_tokens is not None:
            # Ask the lazy graph for the activation dtype. The packed embedding
            # weight itself is uint32 for a quantized checkpoint.
            self.model.receive_dtype = self.model.embed(
                mx.zeros((1, 1), dtype=mx.int32)
            ).dtype
            self.model.embed_tokens = None
        if rank != size - 1:
            self.lm_head = None
        self.pipeline_group = group

    def project(self, h: mx.array, *, prefill: bool) -> mx.array:
        group = self.pipeline_group
        if group is not None and not prefill:
            h = h[:, -1:]
        if self.lm_head is None:
            logits = mx.zeros((h.shape[0], 1, self.vocab_size), dtype=mx.float32)
        else:
            logits = self.lm_head(
                h.astype(mx.float32) if self.unemb_logits_in_fp32 else h
            )
        if group is None or prefill:
            # EXO discards prefill logits. A collective here would deadlock
            # staggered prompt chunks because their stages run out of phase.
            return logits
        # Every rank samples locally. The last rank contributes the next-token
        # logits and all other ranks contribute zeros, preserving the sampler.
        logits = logits.astype(mx.float32)
        mx.eval(logits)
        shared = mx.distributed.all_sum(logits, group=group)
        mx.eval(shared)
        return shared

    def __call__(
        self,
        inputs: mx.array,
        cache: Sequence[Cache | None] | None = None,
        input_embeddings: mx.array | None = None,
    ) -> mx.array:
        h = self.model(inputs, cache, input_embeddings)
        prefill = bool(getattr(self.model.layers[-1], "is_prefill", False))
        return self.project(h, prefill=prefill)


class Model(nn.Module):
    def __init__(self, args: ModelArgs, *, indices: range | None = None) -> None:
        super().__init__()
        self.args = args
        self.model_type = args.model_type
        if indices is None:
            indices = range(args.text_config.num_hidden_layers)
        self.language_model = LanguageModel(args.text_config, indices)

    @property
    def layers(self) -> list[DecoderLayer]:
        return self.language_model.model.layers

    def make_cache(self) -> list[Cache]:
        return [
            ArraysCache(size=2)
            if layer.is_linear_attention
            else CacheList(KVCache(), KVCache())
            for layer in self.layers
        ]

    def sanitize(self, weights: dict[str, mx.array]) -> dict[str, mx.array]:
        return {
            key: value
            for key, value in weights.items()
            if key.startswith(("language_model.model.", "language_model.lm_head."))
        }

    def __call__(
        self,
        inputs: mx.array,
        cache: Sequence[Cache | None] | None = None,
        input_embeddings: mx.array | None = None,
    ) -> mx.array:
        return self.language_model(inputs, cache, input_embeddings)
