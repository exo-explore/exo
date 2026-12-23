from collections.abc import Generator

import mlx.core as mx
import mlx.nn as nn

from exo.shared.types.worker.runner_response import ModelLoadingResponse
from exo.shared.types.worker.shards import PipelineShardMetadata
from exo.worker.engines.mlx.models.kimi_k31.model import Model, PipelineStage
from exo.worker.engines.mlx.sharding.tensor import TensorParallelShardingStrategy


class KimiK31ShardingStrategy(TensorParallelShardingStrategy):
    """Tensor parallelism via ``kimi_k3.Model.shard``: splits KDA heads, MLA heads
    (``q_b_proj``, ``embed_q``, ``unembed_out``, ``g_proj``, ``o_proj``), MoE routed and
    shared experts; keeps the DSA indexer, router, latent projections and Attention
    Residuals replicated."""

    def shard_model(
        self, model: nn.Module
    ) -> Generator[ModelLoadingResponse, None, nn.Module]:
        assert isinstance(model, Model)
        targs = model.language_model.args
        linear_cfg = targs.linear_attn_config or {}
        kda_heads = int(linear_cfg.get("num_heads", targs.num_attention_heads))
        for name, count in (
            ("attention heads", targs.num_attention_heads),
            ("KDA heads", kda_heads),
            ("moe_intermediate_size", targs.moe_intermediate_size or 0),
            ("intermediate_size", targs.intermediate_size),
        ):
            if count % self.N != 0:
                raise ValueError(
                    f"Kimi K3.1's {count} {name} don't divide by {self.N} ranks"
                )

        model.shard(self.group)
        layers = model.layers
        for i, layer in enumerate(layers):
            mx.eval(layer.parameters())
            mx.clear_cache()
            yield ModelLoadingResponse(layers_loaded=i, total=len(layers))
        return model


def pipeline_parallel(
    model: nn.Module,
    group: mx.distributed.Group,
    model_shard_meta: PipelineShardMetadata,
) -> Generator[ModelLoadingResponse, None, nn.Module]:
    """Keep ``[start_layer, end_layer)`` on this rank and pass Attention Residuals
    (``ResidualBlocks`` + hidden state) forward from rank 0 to ``world_size - 1``."""
    assert isinstance(model, Model)
    rank, size = model_shard_meta.device_rank, model_shard_meta.world_size
    assert rank == group.rank() and size == group.size()
    model.set_pipeline_stage(
        PipelineStage(
            group=group,
            start=model_shard_meta.start_layer,
            end=model_shard_meta.end_layer,
            previous_rank=rank - 1 if rank > 0 else None,
            next_rank=rank + 1 if rank < size - 1 else None,
            last_rank=size - 1,
        )
    )
    layers = model.layers
    for i, layer in enumerate(layers):
        mx.eval(layer.parameters())
        mx.clear_cache()
        yield ModelLoadingResponse(layers_loaded=i, total=len(layers))
    return model
