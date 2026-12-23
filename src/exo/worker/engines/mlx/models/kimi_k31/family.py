from exo.worker.engines.mlx.models.family import (
    Architecture,
    ModelClasses,
    ModelFamily,
    OutputParser,
    PromptEncoder,
    TokenizerLoader,
)
from exo.worker.engines.mlx.models.kimi_k31 import prompt, tokenizer
from exo.worker.engines.mlx.models.kimi_k31.model import Model, ModelArgs
from exo.worker.engines.mlx.models.kimi_k31.parser import parse_kimi_k31
from exo.worker.engines.mlx.models.kimi_k31.sharding import (
    KimiK31ShardingStrategy,
    pipeline_parallel,
)
from exo.worker.engines.mlx.models.kimi_k31.spec import SPEC

FAMILY = ModelFamily(
    spec=SPEC,
    architectures=(
        Architecture(
            model_type="kimi_k31",
            model_class=Model,
            tensor_parallel=KimiK31ShardingStrategy,
            pipeline_parallel=pipeline_parallel,
            output_parser=OutputParser(
                parse=parse_kimi_k31, after_thinking_parser=True
            ),
            # DSACache + ArraysCache batch merging is not wired up yet.
            batched_generation=False,
        ),
    ),
    model_classes=(
        ModelClasses(
            model_type="kimi_k31", model_class=Model, model_args_class=ModelArgs
        ),
    ),
    prompt_encoder=PromptEncoder(
        applies_to=prompt.applies_to,
        encode=prompt.encode_prompt,
        model_types=frozenset({"kimi_k31"}),
        exact_think_tags=True,
    ),
    tokenizer_loader=TokenizerLoader(
        applies_to=tokenizer.applies_to,
        load=tokenizer.load_tokenizer,
    ),
)
