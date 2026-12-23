"""Kimi K3.1 Pro (text): mlx-lm's Kimi K3 model plus DSA (DeepSeek Sparse Attention)
indexer, EXO pipeline parallelism with Attention Residuals across arbitrary stage
boundaries, and direct ``input_embeddings`` support for Vision.

Provenance:
- DSA indexer and ``DSACache`` adapted from ``it-academy/Kimi-K3.1-Pro-MLX``
  (``mlx_lm_models/kimi_k31.py``, MIT license).
- Base KDA / MLA / latent MoE / Attention Residuals / TP sharding from
  ``mlx_lm.models.kimi_k3`` (Apple Inc., MIT license).
"""

import os
from dataclasses import dataclass
from typing import Any, Literal, cast

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models import kimi_k3
from mlx_lm.models.base import (
    create_attention_mask,
    create_ssm_mask,
    scaled_dot_product_attention,
)
from mlx_lm.models.cache import ArraysCache, CacheList, KVCache

FP8_MAX = 448.0
INDEXER_FP8 = os.environ.get("K31_INDEXER_FP8", "0") == "1"


@dataclass
class ModelArgs(kimi_k3.ModelArgs):
    model_type: str = "kimi_k31"
    dsa_config: dict[str, Any] | None = None
    media_placeholder_token_id: int = 163605  # <|media_pad|>

    def __post_init__(self) -> None:
        # kimi_k3.TextArgs.from_dict drops unknown keys, so keep dsa_config first.
        if isinstance(self.text_config, dict) and self.dsa_config is None:
            raw_dsa = self.text_config.get("dsa_config")
            if isinstance(raw_dsa, dict):
                self.dsa_config = cast(dict[str, Any], raw_dsa)
        super().__post_init__()


def _fp8_round_trip(x: mx.array, amax_floor: float) -> mx.array:
    """Per-row FP8 E4M3 quantize + dequantize with a UE8M0 power-of-two scale."""
    xf = x.astype(mx.float32)
    amax = mx.maximum(mx.abs(xf).max(axis=-1, keepdims=True), amax_floor)
    scale = mx.power(2.0, mx.ceil(mx.log2(amax / FP8_MAX)))
    y = mx.clip(xf / scale, -FP8_MAX, FP8_MAX)
    return mx.from_fp8(mx.to_fp8(y), dtype=mx.float32) * scale  # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType]


class DSACache(CacheList):
    """``CacheList(MLA KVCache, indexer key KVCache)`` exposing the KVCache mask/offset API."""

    def __init__(self) -> None:
        super().__init__(KVCache(), KVCache())

    def _mla(self) -> KVCache:
        return cast(KVCache, self[0])

    @property
    def offset(self) -> int:  # pyright: ignore[reportIncompatibleVariableOverride]
        return self._mla().offset

    @offset.setter
    def offset(self, value: int) -> None:
        # The prefix cache sets the offset after trimming an entry to a shared prefix
        for i in range(2):
            cast(KVCache, self[i]).offset = value

    def size(self) -> int:
        return self._mla().offset

    def make_mask(
        self, *args: object, **kwargs: object
    ) -> mx.array | Literal["causal"] | None:
        return self._mla().make_mask(*args, **kwargs)

    def empty(self) -> bool:
        return self._mla().offset == 0

    def extract(self, idx: int) -> "DSACache":
        c = DSACache()
        inners = cast(tuple[Any, ...], getattr(self, "caches"))  # noqa: B009
        setattr(c, "caches", tuple(x.extract(idx) for x in inners))  # noqa: B010
        return c


class KimiK31Indexer(nn.Module):
    """DSA sparse-attention indexer: scores all cached keys and selects ``index_topk``."""

    def __init__(self, args: kimi_k3.TextArgs, dsa: dict[str, Any]) -> None:
        super().__init__()
        if dsa.get("index_rope_dim", 0) != 0:
            raise ValueError("kimi_k31: index_rope_dim > 0 is not supported")
        if dsa.get("index_k_norm_type", "layernorm") != "layernorm":
            raise ValueError(
                "kimi_k31: only index_k_norm_type=layernorm is supported"
            )
        if dsa.get("index_topk_freq", 1) != 1:
            raise ValueError("kimi_k31: index_topk_freq != 1 is not supported")
        if args.q_lora_rank is None:
            raise ValueError("kimi_k31: DSA indexer requires q_lora_rank")

        self.n_heads: int = int(cast(int, dsa["index_num_heads"]))
        self.head_dim: int = int(cast(int, dsa["index_head_dim"]))
        self.index_topk: int = int(cast(int, dsa["index_topk"]))
        self.wq_b = nn.Linear(
            args.q_lora_rank, self.n_heads * self.head_dim, bias=False
        )
        self.wk = nn.Linear(args.hidden_size, self.head_dim, bias=False)
        self.k_norm = nn.LayerNorm(self.head_dim, eps=args.rms_norm_eps)
        self.weights_proj = nn.Linear(args.hidden_size, self.n_heads, bias=False)
        self.weight_scale: float = self.head_dim**-0.5 * self.n_heads**-0.5
        self.score_block: int = 4096

    def __call__(
        self,
        x: mx.array,
        qr: mx.array,
        mask: mx.array | None,
        cache: KVCache | None = None,
    ) -> mx.array | None:
        """Top-k key indices ``[B, 1, L, K]``, or ``None`` when all keys fit within top-k."""
        b, seq_len, _ = x.shape
        q = self.wq_b(qr).reshape(b, seq_len, self.n_heads, self.head_dim)
        k = self.wk(x)
        k_norm_w = cast(mx.array, self.k_norm.weight)
        k_norm_b = cast(mx.array, self.k_norm.bias)
        k = mx.fast.layer_norm(
            k.astype(mx.float32),
            k_norm_w.astype(mx.float32),
            k_norm_b.astype(mx.float32),
            self.k_norm.eps,
        ).astype(x.dtype)
        k = k.reshape(b, 1, seq_len, self.head_dim)
        if cache is not None:
            k, _ = cache.update_and_fetch(k, k)
            # Values are unused by the indexer; share the buffer to avoid a copy.
            cache.values = cache.keys
        n_keys = int(k.shape[2])
        if n_keys <= self.index_topk:
            return None

        if INDEXER_FP8:
            q = _fp8_round_trip(q, 1e-10)
            k = _fp8_round_trip(k, 1e-4)
        else:
            q, k = q.astype(mx.float32), k.astype(mx.float32)
        q = q.transpose(0, 2, 1, 3)  # [B, H, L, D]
        w = self.weights_proj(x).astype(mx.float32) * self.weight_scale
        w = w.transpose(0, 2, 1)[..., None]  # [B, H, L, 1]

        best_v: mx.array | None = None
        best_i: mx.array | None = None
        top_k, block = self.index_topk, self.score_block
        for s0 in range(0, n_keys, block):
            s1 = min(n_keys, s0 + block)
            sc = (mx.maximum(q @ k[:, :, s0:s1].swapaxes(-1, -2), 0) * w).sum(
                axis=1, keepdims=True
            )  # [B, 1, L, blk]
            if mask is not None:
                sc = mx.where(mask[..., s0:s1], sc, -mx.inf)
            ids = mx.broadcast_to(mx.arange(s0, s1, dtype=mx.int32), sc.shape)
            if best_v is not None and best_i is not None:
                sc = mx.concatenate([best_v, sc], axis=-1)
                ids = mx.concatenate([best_i, ids], axis=-1)
            if int(sc.shape[-1]) > top_k:
                pos = mx.argpartition(sc, kth=-top_k, axis=-1)[..., -top_k:]
                sc = mx.take_along_axis(sc, pos, axis=-1)
                ids = mx.take_along_axis(ids, pos, axis=-1)
            best_v, best_i = sc, ids
        assert best_i is not None
        return mx.stop_gradient(best_i)


class KimiK31DSAAttention(kimi_k3.KimiK3MLAAttention):
    """Kimi K3 MLA attention augmented with the K3.1 DSA sparse-attention indexer."""

    def __init__(self, args: kimi_k3.TextArgs, dsa: dict[str, Any]) -> None:
        super().__init__(args)
        self.indexer = KimiK31Indexer(args, dsa)

    def __call__(
        self,
        x: mx.array,
        mask: mx.array | None = None,
        cache: KVCache | DSACache | None = None,
    ) -> mx.array:
        b, seq_len, _ = x.shape
        mla_cache: KVCache | None = None
        idx_cache: KVCache | None = None
        if isinstance(cache, CacheList):
            mla_cache = cast(KVCache, cache[0])
            idx_cache = cast(KVCache, cache[1])
        elif cache is not None:
            mla_cache = cache

        qr = self.q_a_layernorm(self.q_a_proj(x))
        q = self.q_b_proj(qr)
        q = q.reshape(b, seq_len, self.num_heads, self.q_head_dim).transpose(0, 2, 1, 3)
        q_nope, q_pe = mx.split(q, [self.qk_nope_head_dim], axis=-1)

        compressed_kv = self.kv_a_proj_with_mqa(x)
        compressed_kv, k_pe = mx.split(compressed_kv, [self.kv_lora_rank], axis=-1)
        k_pe = k_pe.reshape(b, seq_len, 1, self.qk_rope_head_dim).transpose(0, 2, 1, 3)
        kv_latent = mx.expand_dims(self.kv_a_layernorm(compressed_kv), axis=1)
        if mla_cache is not None:
            kv_latent, k_pe = mla_cache.update_and_fetch(kv_latent, k_pe)

        topk = self.indexer(x, qr, mask, idx_cache)
        if topk is not None:
            n_keys = int(kv_latent.shape[2])
            sel = mx.put_along_axis(
                mx.zeros((b, 1, seq_len, n_keys), dtype=mx.bool_),
                topk,
                mx.array(True),
                axis=-1,
            )
            mask = sel if mask is None else mx.logical_and(mask, sel)

        pe_scores = (q_pe * self.scale) @ k_pe.swapaxes(-1, -2)
        if mask is not None:
            pe_scores = mx.where(
                mask,
                pe_scores,
                mx.array(mx.finfo(pe_scores.dtype).min, pe_scores.dtype),
            )
        if seq_len == 1:
            q_nope = self.embed_q(q_nope)
            k = v = kv_latent
        else:
            k = self.embed_q(kv_latent, transpose=False)
            v = self.unembed_out(kv_latent)
        output = scaled_dot_product_attention(
            q_nope, k, v, cache=mla_cache, scale=self.scale, mask=pe_scores
        )
        if seq_len == 1:
            output = self.unembed_out(output)
        output = output.transpose(0, 2, 1, 3).reshape(b, seq_len, -1)
        if self.use_gate:
            output = output * mx.sigmoid(self.g_proj(x))
        return self.o_proj(output)


@dataclass
class PipelineStage:
    """Where a rank sits in an EXO pipeline: arbitrary ``[start, end)`` layer range and
    its neighbours (rank 0 holds the first layers, ``last_rank`` holds the final ones)."""

    group: mx.distributed.Group
    start: int
    end: int
    previous_rank: int | None
    next_rank: int | None
    last_rank: int
    in_blocks: int = 0


def _anchor_cache_dependency(cache_entry: object, dep: mx.array) -> None:
    """Ensure distributed sends evaluate before lazy cache writes are discarded."""
    if cache_entry is None:
        return
    if isinstance(cache_entry, CacheList):
        for i in range(2):
            inner = cast(KVCache, cache_entry[i])
            if inner.keys is not None:
                inner.keys = mx.depends(inner.keys, dep)
    elif isinstance(cache_entry, ArraysCache):
        for i in range(len(cache_entry.cache)):
            item = cache_entry.cache[i]
            if item is not None:
                cache_entry.cache[i] = mx.depends(item, dep)
    elif hasattr(cache_entry, "keys"):
        keys = cast(mx.array | None, getattr(cache_entry, "keys"))  # noqa: B009
        if keys is not None:
            setattr(cache_entry, "keys", mx.depends(keys, dep))  # noqa: B010


def _forward_text_model(
    text_model: kimi_k3.KimiK3TextModel,
    inputs: mx.array,
    cache: list[Any] | None,
    input_embeddings: mx.array | None,
    stage: PipelineStage | None,
) -> mx.array:
    """Run ``KimiK3TextModel`` with ``input_embeddings`` and EXO rank-0-first pipeline
    stages (packing Attention Residuals ``ResidualBlocks`` across arbitrary layer cuts)."""
    h = (
        input_embeddings
        if input_embeddings is not None
        else text_model.embed_tokens(inputs)
    )
    boundary_dtype = h.dtype
    batch = int(h.shape[0])

    start_idx = text_model.start_idx
    end_idx = text_model.end_idx
    num_layers = end_idx - start_idx
    layer_caches: list[Any] = cache if cache is not None else [None] * num_layers

    ssm_mask = (
        create_ssm_mask(h, layer_caches[text_model.ssm_idx])
        if text_model.ssm_idx is not None
        else None
    )
    attn_mask_raw = (
        create_attention_mask(
            h, layer_caches[text_model.attn_idx], return_array=True
        )
        if text_model.attn_idx is not None
        else None
    )
    attn_mask = attn_mask_raw if isinstance(attn_mask_raw, mx.array) else None

    blocks = (
        kimi_k3.ResidualBlocks(text_model.args.rms_norm_eps)
        if text_model.use_attn_res
        else None
    )

    if stage is not None and stage.previous_rank is not None:
        # Materialize before distributed recv so Metal GPU watchdog cannot time out.
        mx.eval(h)
        if blocks is not None:
            template = mx.zeros((stage.in_blocks + 1, *h.shape), boundary_dtype)
            packed = mx.distributed.recv_like(
                template, stage.previous_rank, group=stage.group
            )
            mx.eval(packed)
            h = packed[-1]
            if stage.in_blocks > 0:
                blocks.raw = packed[:-1]
                xf = blocks.raw.astype(mx.float32)
                blocks.inv_rms = mx.rsqrt(
                    (xf * xf).mean(axis=-1) + text_model.args.rms_norm_eps
                )
        else:
            h = mx.distributed.recv_like(h, stage.previous_rank, group=stage.group)
            mx.eval(h)

    for i in range(num_layers):
        layer = text_model.layers[start_idx + i]
        assert layer is not None
        mask = ssm_mask if layer.is_linear else attn_mask
        h, blocks = layer(h, mask=mask, cache=layer_caches[i], blocks=blocks)

    if stage is not None and stage.next_rank is not None:
        if blocks is not None:
            if blocks.raw is None:
                packed = h[None].astype(boundary_dtype)
            else:
                packed = mx.concatenate([blocks.raw, h[None]]).astype(boundary_dtype)
            mx.eval(packed)
            sent = mx.distributed.send(packed, stage.next_rank, group=stage.group)
            mx.eval(sent)
            h = sent[-1]
        else:
            out_h = h.astype(boundary_dtype)
            mx.eval(out_h)
            sent = mx.distributed.send(out_h, stage.next_rank, group=stage.group)
            mx.eval(sent)
            h = sent
        if layer_caches:
            _anchor_cache_dependency(layer_caches[-1], h)
    elif blocks is not None:
        if text_model.training or text_model._output_res_w_eff is None:
            text_model._output_res_w_eff = (
                text_model.output_attn_res_norm.weight.astype(mx.float32)
                * text_model.output_attn_res_proj.weight.reshape(-1)
            )
        h = kimi_k3._attn_res_mix(  # pyright: ignore[reportPrivateUsage]
            blocks,
            h,
            text_model._output_res_w_eff,
            text_model.args.rms_norm_eps,
            not text_model.training,
        )

    if stage is not None and stage.group.size() > 1:
        out_h = h.astype(boundary_dtype)
        mx.eval(out_h)
        gathered = mx.distributed.all_gather(out_h, group=stage.group)
        mx.eval(gathered)
        h = gathered[stage.last_rank * batch : (stage.last_rank + 1) * batch]
        mx.eval(h)

    return text_model.norm(h)


class Model(kimi_k3.Model):
    """Kimi K3.1 Pro language model with DSA sparse-attention layers."""

    def __init__(self, args: ModelArgs) -> None:
        super().__init__(args)
        self._stage: PipelineStage | None = None
        dsa = dict(args.dsa_config or {})
        raw_dsa_layers = dsa.get("dsa_layers") or []
        self.dsa_layers: set[int] = {
            int(idx) for idx in cast(list[int], raw_dsa_layers)
        }
        if self.dsa_layers:
            targs = self.language_model.args
            for i, layer in enumerate(self.language_model.model.layers):
                if layer is not None and (i + 1) in self.dsa_layers and not layer.is_linear:
                    layer.self_attn = KimiK31DSAAttention(targs, dsa)

    def set_pipeline_stage(self, stage: PipelineStage) -> None:
        """Keep only ``[stage.start, stage.end)`` layers while preserving indices."""
        text_model = self.language_model.model
        text_model.pipeline_rank = stage.group.rank()
        text_model.pipeline_size = stage.group.size()
        text_model.start_idx = stage.start
        text_model.end_idx = stage.end
        text_model.num_layers = stage.end - stage.start
        text_model.layers = [
            layer if stage.start <= i < stage.end else None
            for i, layer in enumerate(text_model.layers)
        ]
        if text_model.use_attn_res:
            block_size = text_model.args.attn_res_block_size
            assert block_size is not None and block_size > 0
            stage.in_blocks = (
                (stage.start + block_size - 1) // block_size if stage.start > 0 else 0
            )
            text_model.in_blocks = stage.in_blocks
        else:
            stage.in_blocks = 0
            text_model.in_blocks = 0
        text_model._set_cache_indices()  # pyright: ignore[reportPrivateUsage]
        self._stage = stage

    def __call__(
        self,
        inputs: mx.array,
        cache: list[Any] | None = None,
        input_embeddings: mx.array | None = None,
    ) -> mx.array:
        out = _forward_text_model(
            self.language_model.model,
            inputs,
            cache,
            input_embeddings,
            self._stage,
        )
        if self.language_model.lm_head is None:
            return self.language_model.model.embed_tokens.as_linear(out)
        return self.language_model.lm_head(out)

    def make_cache(self) -> list[ArraysCache | KVCache | DSACache]:
        caches: list[ArraysCache | KVCache | DSACache] = []
        for layer in self.layers:
            if layer.is_linear:
                caches.append(ArraysCache(size=2))
            elif isinstance(layer.self_attn, KimiK31DSAAttention):
                caches.append(DSACache())
            else:
                caches.append(KVCache())
        return caches
