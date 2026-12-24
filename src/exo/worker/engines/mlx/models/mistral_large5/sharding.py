import mlx.nn as nn

from exo.worker.engines.mlx.models.mistral_large5.model import Model
from exo.worker.engines.mlx.sharding.blocks import LayerCallable
from exo.worker.engines.mlx.sharding.pipeline import PipelineLastLayer


def fix_pipeline_shard(
    model: nn.Module,
    inner_model_instance: nn.Module,
    layers: list[LayerCallable],
    start_layer: int,
    end_layer: int,
) -> None:
    """Drop unused lazy endpoint weights before the worker evaluates the shard."""
    assert isinstance(model, Model)
    boundary = layers[-1]
    assert isinstance(boundary, PipelineLastLayer)
    model.language_model.assign_endpoints(boundary.r, boundary.s, boundary.group)
