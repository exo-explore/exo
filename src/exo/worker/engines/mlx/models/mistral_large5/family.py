from exo.worker.engines.mlx.models.family import Architecture, ModelClasses, ModelFamily
from exo.worker.engines.mlx.models.mistral_large5.loading import load_stage
from exo.worker.engines.mlx.models.mistral_large5.model import Model, ModelArgs
from exo.worker.engines.mlx.models.mistral_large5.sharding import fix_pipeline_shard
from exo.worker.engines.mlx.models.mistral_large5.spec import SPEC

# Each sparse layer owns its indexer. One [batch, tokens, streams, hidden] tensor
# crosses the standard pipeline boundary, and each shard builds its own caches.
FAMILY = ModelFamily(
    spec=SPEC,
    architectures=(
        Architecture(
            model_type="mistral_large5",
            model_class=Model,
            fix_pipeline_shard=fix_pipeline_shard,
            batched_generation=False,
            pipeline_prefill_limit=128,
        ),
    ),
    model_classes=(
        ModelClasses(
            model_type="mistral_large5",
            model_class=Model,
            model_args_class=ModelArgs,
            load_pipeline_stage=load_stage,
        ),
    ),
)
