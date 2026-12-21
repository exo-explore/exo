"""Type stubs for mlx_lm.models.kimi_k3"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import mlx.core as mx
import mlx.nn as nn

from .base import BaseModelArgs
from .cache import ArraysCache, KVCache
from .mla import MultiLinear
from .switch_layers import SwitchGLU

@dataclass
class TextArgs(BaseModelArgs):
    model_type: str = ...
    vocab_size: int = ...
    hidden_size: int = ...
    num_hidden_layers: int = ...
    num_attention_heads: int = ...
    num_key_value_heads: int = ...
    intermediate_size: int = ...
    rms_norm_eps: float = ...
    max_position_embeddings: int = ...
    linear_attn_config: dict[str, Any] | None = ...
    hidden_act: str = ...
    activation_situ_beta: float | None = ...
    activation_situ_linear_beta: float | None = ...
    attn_res_block_size: int | None = ...
    q_lora_rank: int | None = ...
    kv_lora_rank: int | None = ...
    qk_nope_head_dim: int | None = ...
    qk_rope_head_dim: int | None = ...
    v_head_dim: int | None = ...
    mla_use_nope: bool = ...
    mla_use_output_gate: bool = ...
    num_experts: int | None = ...
    num_experts_per_token: int = ...
    num_shared_experts: int = ...
    moe_intermediate_size: int | None = ...
    moe_router_activation_func: str = ...
    moe_renormalize: bool = ...
    routed_scaling_factor: float = ...
    first_k_dense_replace: int = ...
    moe_layer_freq: int = ...
    use_grouped_topk: bool = ...
    num_expert_group: int = ...
    topk_group: int = ...
    routed_expert_hidden_size: int | None = ...
    latent_moe_use_norm: bool = ...
    tie_word_embeddings: bool = ...

@dataclass
class ModelArgs(BaseModelArgs):
    text_config: TextArgs | dict[str, Any]
    model_type: str = ...
    def __post_init__(self) -> None: ...

class ResidualBlocks:
    eps: float
    raw: mx.array | None
    inv_rms: mx.array | None
    def __init__(self, eps: float) -> None: ...
    def append(self, x: mx.array) -> None: ...

def _attn_res_mix(
    blocks: ResidualBlocks,
    partial_sum: mx.array,
    w_eff: mx.array,
    eps: float,
    use_kernel: bool = True,
) -> mx.array: ...

class KimiK3MLP(nn.Module):
    gate_proj: nn.Linear
    up_proj: nn.Linear
    down_proj: nn.Linear
    def __init__(
        self, args: TextArgs, intermediate_size: int | None = None
    ) -> None: ...
    def __call__(self, x: mx.array) -> mx.array: ...

class KimiK3DeltaAttention(nn.Module):
    layer_idx: int
    num_heads: int
    head_dim: int
    conv_kernel: int
    projection_dim: int
    scale: float
    lower_bound: float | None
    use_full_rank_gate: bool
    qkv_proj: nn.Linear
    qkv_conv: nn.Module
    f_a_proj: nn.Linear
    f_b_proj: nn.Linear
    b_proj: nn.Linear
    g_proj: nn.Linear
    g_a_proj: nn.Linear
    g_b_proj: nn.Linear
    A_log: mx.array
    dt_bias: mx.array
    o_norm: nn.RMSNorm
    o_proj: nn.Linear
    def __init__(self, args: TextArgs, layer_idx: int) -> None: ...
    def __call__(
        self,
        x: mx.array,
        mask: mx.array | None = None,
        cache: Any | None = None,
    ) -> mx.array: ...

class KimiK3MLAAttention(nn.Module):
    num_heads: int
    qk_nope_head_dim: int
    qk_rope_head_dim: int
    q_head_dim: int
    v_head_dim: int
    q_lora_rank: int | None
    kv_lora_rank: int
    scale: float
    use_gate: bool
    q_a_proj: nn.Linear
    q_a_layernorm: nn.RMSNorm
    q_b_proj: nn.Linear
    q_proj: nn.Linear
    kv_a_proj_with_mqa: nn.Linear
    kv_a_layernorm: nn.RMSNorm
    embed_q: MultiLinear
    unembed_out: MultiLinear
    o_proj: nn.Linear
    g_proj: nn.Linear
    def __init__(self, args: TextArgs) -> None: ...
    def __call__(
        self,
        x: mx.array,
        mask: mx.array | None = None,
        cache: KVCache | None = None,
    ) -> mx.array: ...

class KimiK3SparseMoE(nn.Module):
    args: TextArgs
    latent_size: int | None
    gate: nn.Linear
    switch_mlp: SwitchGLU
    e_score_correction_bias: mx.array
    routed_expert_down_proj: nn.Linear
    routed_expert_up_proj: nn.Linear
    routed_expert_norm: nn.RMSNorm | None
    shared_experts: KimiK3MLP | None
    sharding_group: mx.distributed.Group | None
    def __init__(self, args: TextArgs) -> None: ...
    def __call__(self, x: mx.array) -> mx.array: ...

class KimiK3DecoderLayer(nn.Module):
    eps: float
    is_linear: bool
    self_attn: KimiK3DeltaAttention | KimiK3MLAAttention
    mlp: KimiK3SparseMoE | KimiK3MLP
    input_layernorm: nn.RMSNorm
    post_attention_layernorm: nn.RMSNorm
    use_attn_res: bool
    is_block_start: bool
    def __init__(self, args: TextArgs, layer_idx: int) -> None: ...
    def __call__(
        self,
        x: mx.array,
        mask: mx.array | None = None,
        cache: Any | None = None,
        blocks: ResidualBlocks | None = None,
    ) -> tuple[mx.array, ResidualBlocks | None]: ...

class KimiK3TextModel(nn.Module):
    args: TextArgs
    embed_tokens: nn.Embedding
    layers: list[KimiK3DecoderLayer | None]
    norm: nn.RMSNorm
    use_attn_res: bool
    output_attn_res_proj: nn.Linear
    output_attn_res_norm: nn.RMSNorm
    _output_res_w_eff: mx.array | None
    pipeline_rank: int
    pipeline_size: int
    start_idx: int
    end_idx: int
    num_layers: int
    in_blocks: int
    ssm_idx: int | None
    attn_idx: int | None
    def __init__(self, args: TextArgs) -> None: ...
    def _set_cache_indices(self) -> None: ...
    def pipeline(self, group: mx.distributed.Group) -> None: ...
    def __call__(
        self,
        inputs: mx.array,
        cache: list[Any] | None = None,
    ) -> mx.array: ...

class LanguageModel(nn.Module):
    args: TextArgs
    model: KimiK3TextModel
    lm_head: nn.Linear | None
    def __init__(self, args: TextArgs) -> None: ...
    def __call__(
        self,
        inputs: mx.array,
        cache: list[Any] | None = None,
    ) -> mx.array: ...
    @property
    def layers(self) -> list[KimiK3DecoderLayer]: ...
    def make_cache(self) -> list[ArraysCache | KVCache]: ...
    def sanitize(self, weights: dict[str, mx.array]) -> dict[str, mx.array]: ...
    @property
    def cast_predicate(self) -> Callable[[str], bool]: ...
    @property
    def quant_predicate(self) -> Callable[[str, nn.Module], bool | dict[str, int]]: ...

class Model(nn.Module):
    args: ModelArgs
    model_type: str
    language_model: LanguageModel
    def __init__(self, args: ModelArgs) -> None: ...
    def __call__(
        self,
        inputs: mx.array,
        cache: list[Any] | None = None,
    ) -> mx.array: ...
    @property
    def model(self) -> KimiK3TextModel: ...
    @property
    def layers(self) -> list[KimiK3DecoderLayer]: ...
    def make_cache(self) -> list[ArraysCache | KVCache]: ...
    def shard(self, group: mx.distributed.Group | None = None) -> None: ...
    def sanitize(self, weights: dict[str, mx.array]) -> dict[str, mx.array]: ...
    @property
    def cast_predicate(self) -> Callable[[str], bool]: ...
    @property
    def quant_predicate(self) -> Callable[[str, nn.Module], bool | dict[str, int]]: ...
