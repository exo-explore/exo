"""Build just the assigned decoder blocks, retaining the checkpoint's global IDs."""

import json
from pathlib import Path
from typing import cast

import mlx.core as mx
import mlx.nn as nn
from pydantic import BaseModel

from .model import Model, ModelArgs

_LAYERS = "language_model.model.layers."
_EMBED = "language_model.model.embed_tokens."
_HEAD = "language_model.lm_head."


class _Index(BaseModel):
    weight_map: dict[str, str]


def _local_name(key: str, indices: range, count: int) -> str | None:
    if key.startswith(_LAYERS):
        number, _, rest = key.removeprefix(_LAYERS).partition(".")
        if int(number) in indices:
            return f"{_LAYERS}{int(number) - indices.start}.{rest}"
        return None
    if key.startswith(_HEAD):
        return key if indices.stop == count else None
    if key.startswith(_EMBED) and indices.start:
        return None
    # The readout and norm are small and shared by all pipeline stages.
    return key if key.startswith("language_model.model.") else None


def load_stage(path: Path, start: int, end: int) -> Model:
    model = plan_stage(path, start, end)
    materialize_endpoints(model)
    return model


def materialize_endpoints(model: Model) -> None:
    # Load the one large endpoint before the layers. Leaving it until the
    # final whole-model eval makes its temporary allocations land at peak RAM.
    language = model.language_model
    decoder = language.model
    for module in (
        decoder.embed_tokens,
        decoder.norm,
        decoder.wide_residual_readout,
        language.lm_head,
    ):
        if module is not None:
            mx.eval(module.parameters())
    mx.clear_cache()


def plan_stage(path: Path, start: int, end: int) -> Model:
    """Load lazy arrays by filename. The worker evaluates one local layer at a time."""
    config = cast(dict[str, object], json.loads((path / "config.json").read_bytes()))
    args = ModelArgs.from_dict(config)
    count = args.text_config.num_hidden_layers
    if not 0 <= start < end <= count:
        raise ValueError(f"Invalid pipeline range [{start}, {end}) for {count} layers")
    # EXO derives the prefix position from KV offsets. A recurrent-only
    # stage would report zero and disagree with its peers on cache reuse.
    if "full_attention" not in args.text_config.layer_types[start:end]:
        raise ValueError("Each pipeline stage needs a full attention layer")
    if "linear_attention" not in args.text_config.layer_types[start:end]:
        raise ValueError(
            "Each pipeline stage needs a recurrent layer for consistent rollback"
        )
    indices = range(start, end)
    model = Model(args, indices=indices)
    index = path / "model.safetensors.index.json"
    names: set[str] | None = None
    if index.exists():
        mapping = _Index.model_validate_json(index.read_bytes()).weight_map
        names = {
            filename
            for key, filename in mapping.items()
            if _local_name(key, indices, count) is not None or key.startswith(_EMBED)
        }
    weights: dict[str, mx.array] = {}
    # recv_like needs the activation dtype, not the packed embedding's uint32
    # dtype. Inspect only lazy metadata on receiving ranks.
    embedding: dict[str, mx.Dtype] = {}
    for shard in sorted(path.glob("model*.safetensors")):
        if names is not None and shard.name not in names:
            continue
        tensors = cast(dict[str, mx.array], mx.load(str(shard)))
        for key, tensor in tensors.items():
            if start and key.startswith(_EMBED):
                embedding[key] = tensor.dtype
            local = _local_name(key, indices, count)
            if local is not None:
                if local in weights:
                    raise ValueError(f"Duplicate checkpoint tensor {key}")
                weights[local] = tensor
        del tensors
    if start:
        dtype = embedding.get(_EMBED + "scales", embedding.get(_EMBED + "weight"))
        if dtype is None or dtype not in (mx.float16, mx.bfloat16, mx.float32):
            raise ValueError("Missing or unsupported embedding activation dtype")
        model.language_model.model.receive_dtype = dtype

    quant = cast(dict[str, object] | None, config.get("quantization"))
    if quant is not None:
        overrides = {
            local.removesuffix(".weight"): cast(dict[str, int | str], spec)
            for key, spec in quant.items()
            if isinstance(spec, dict)
            and (local := _local_name(key + ".weight", indices, count)) is not None
        }

        def predicate(name: str, _: nn.Module) -> bool | dict[str, int | str]:
            return overrides.get(name, name + ".scales" in weights)

        nn.quantize(
            model,
            bits=cast(int, quant["bits"]),
            group_size=cast(int, quant["group_size"]),
            mode=cast(str, quant.get("mode", "affine")),
            class_predicate=predicate,
        )
    model.load_weights(list(weights.items()), strict=True)
    model.eval()
    return model
