import json
from enum import Enum
from typing import Annotated, Any, cast

import aiofiles
import aiofiles.os as aios
import tomlkit
from anyio import Path, open_file
from huggingface_hub import model_info
from loguru import logger
from pydantic import (
    AliasChoices,
    BaseModel,
    Field,
    PositiveInt,
    ValidationError,
    ValidationInfo,
    field_validator,
    model_validator,
)
from tomlkit.exceptions import TOMLKitError

from exo.shared.constants import (
    EXO_CUSTOM_MODEL_CARDS_DIR,
    EXO_ENABLE_IMAGE_MODELS,
    EXO_MODELS_DIRS,
    RESOURCES_DIR,
)
from exo.shared.types.backends import Backend
from exo.shared.types.common import ModelId
from exo.shared.types.memory import Memory
from exo.shared.types.text_generation import ReasoningDialect
from exo.utils.pydantic_ext import FrozenModel
from exo.worker.engines.mlx.models.spec_registry import tensor_parallel_architectures

# kinda ugly...
# TODO: load search path from config.toml
_custom_cards_dir = Path(str(EXO_CUSTOM_MODEL_CARDS_DIR))
_BUILTIN_CARD_DIRS = [
    Path(RESOURCES_DIR) / "inference_model_cards",
    Path(RESOURCES_DIR) / "image_model_cards",
]


class _CardCache:
    def __init__(self):
        self.cc: dict[ModelId, "ModelCard"] = {}

    def get(self, model_id: ModelId) -> "ModelCard | None":
        return self.cc.get(model_id)

    async def save(self, card: "ModelCard"):
        self.cc[card.model_id] = card
        try:
            await card.save_to_custom_dir()
        except OSError as e:
            logger.warning(f"failed to save custom model card ({e.strerror})")

    async def pop(self, model_id: ModelId) -> "ModelCard | None":
        """Delete a user-added custom model card. Returns True if deleted."""
        card_path = _custom_cards_dir / (ModelId(model_id).normalize() + ".toml")
        try:
            if await card_path.exists():
                await card_path.unlink()
                return self.cc.pop(model_id, None)
        except OSError as e:
            logger.warning(f"failed to delete custom model card ({e.strerror})")

    async def list_all(self) -> list["ModelCard"]:
        if len(self.cc) == 0:
            await self.refresh()
        if EXO_ENABLE_IMAGE_MODELS:
            return list(self.cc.values())
        return [c for c in self.cc.values() if not _is_image_card(c)]

    async def list_custom(self) -> list["ModelCard"]:
        """The user-added cards saved on this node."""
        await self.refresh()
        return [c for c in self.cc.values() if c.is_custom]

    async def _load_cards_from_dir(
        self,
        directory: Path,
        into: dict[ModelId, "ModelCard"],
        *,
        is_custom: bool,
    ) -> None:
        """Read all TOML model cards in a directory into `into`, skipping cards already
        read or already in the cache."""
        async for toml_file in directory.rglob("*.toml"):
            try:
                card = await ModelCard.load_from_path(toml_file)
                if is_custom:
                    card = card.model_copy(update={"is_custom": True})
                if card.model_id not in into and self.get(card.model_id) is None:
                    into[card.model_id] = card
            except (ValidationError, TOMLKitError) as e:
                logger.opt(exception=e).warning(
                    f"failed to validate model card at {toml_file}"
                )

    async def refresh(self) -> None:
        # Read every card before adding any. Each file read yields to the event loop, and
        # list_all, called meanwhile (e.g. by the API while the downloader's first call is
        # still reading), would otherwise return the cards read so far as the catalog.
        loaded: dict[ModelId, ModelCard] = {}
        for path in _BUILTIN_CARD_DIRS:
            await self._load_cards_from_dir(path, loaded, is_custom=False)
        await self._load_cards_from_dir(_custom_cards_dir, loaded, is_custom=True)
        for model_id, card in loaded.items():
            self.cc.setdefault(model_id, card)


card_cache = _CardCache()


def detect_vision_from_config(model_id: ModelId) -> "VisionCardConfig | None":
    normalized = model_id.normalize()
    for model_dir in [d / normalized for d in EXO_MODELS_DIRS]:
        config_path = model_dir / "config.json"
        if not config_path.exists():
            continue
        try:
            with open(config_path) as f:
                raw = json.load(f)  # type: ignore
            return ConfigData.model_validate(
                raw, context={"model_id": str(model_id)}
            ).vision
        except Exception:
            continue
    return None


def _is_image_card(card: "ModelCard") -> bool:
    return any(t in (ModelTask.TextToImage, ModelTask.ImageToImage) for t in card.tasks)


class ModelTask(str, Enum):
    TextGeneration = "TextGeneration"
    TextToImage = "TextToImage"
    ImageToImage = "ImageToImage"


class ComponentInfo(FrozenModel):
    component_name: str
    component_path: str
    storage_size: Memory
    n_layers: PositiveInt | None = None
    can_shard: bool
    safetensors_index_filename: str | None = None


class VisionCardConfig(FrozenModel):
    image_token_id: int
    model_type: str
    weights_repo: str = ""
    image_token: str | None = None
    processor_repo: str | None = None


class SamplingValues(FrozenModel):
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    min_p: float | None = None
    repetition_penalty: float | None = None
    presence_penalty: float | None = None
    frequency_penalty: float | None = None


class SamplingDefaults(SamplingValues):
    thinking: SamplingValues | None = None
    non_thinking: SamplingValues | None = None


class ModelCard(FrozenModel):
    model_id: ModelId
    storage_size: Memory
    # The memory the model takes once loaded, when it differs from storage_size (the
    # download): for a model that never loads parts of its checkpoint, or leaves some
    # weights on disk and reads them while running. Placement and the runner's memory
    # sizing use it (see resident_size); downloads use storage_size.
    memory_size: Memory | None = None
    n_layers: PositiveInt
    hidden_size: PositiveInt
    supports_tensor: bool
    num_key_value_heads: PositiveInt | None = None
    tasks: list[ModelTask]
    components: list[ComponentInfo] | None = None
    family: str = ""
    # config.json `model_type` of the checkpoint. The master looks up the model's family
    # (placement rules) by it; see exo.worker.engines.mlx.models.
    model_type: str | None = None
    quantization: str = ""
    base_model: str = ""
    capabilities: list[str] = []
    backends: list[Backend]
    reasoning_dialect: ReasoningDialect = "none"
    context_length: int = 0
    uses_cfg: bool = False
    trust_remote_code: bool = True
    is_custom: bool = False
    vision: VisionCardConfig | None = None
    sampling_defaults: SamplingDefaults = Field(default_factory=SamplingDefaults)

    @property
    def resident_size(self) -> Memory:
        """The memory the model needs once loaded."""
        return self.memory_size if self.memory_size is not None else self.storage_size

    @model_validator(mode="after")
    def _autodetect_vision(self) -> "ModelCard":
        if self.vision is None:
            detected = detect_vision_from_config(self.model_id)
            if detected is not None:
                object.__setattr__(self, "vision", detected)
        return self

    @model_validator(mode="after")
    def _fill_vision_weights_repo(self) -> "ModelCard":
        if self.vision is not None and not self.vision.weights_repo:
            object.__setattr__(
                self,
                "vision",
                self.vision.model_copy(update={"weights_repo": str(self.model_id)}),
            )
        return self

    @field_validator("tasks", mode="before")
    @classmethod
    def _validate_tasks(cls, v: list[str | ModelTask]) -> list[ModelTask]:
        return [item if isinstance(item, ModelTask) else ModelTask(item) for item in v]

    @field_validator("backends", mode="before")
    @classmethod
    def _validate_backends(cls, v: list[str | Backend]) -> list[Backend]:
        return [item if isinstance(item, Backend) else Backend(item) for item in v]

    async def save(self, path: Path) -> None:
        async with await open_file(path, "w") as f:
            py = self.model_dump(exclude_none=True, exclude={"is_custom"})
            data = tomlkit.dumps(py)  # pyright: ignore[reportUnknownMemberType]
            await f.write(data)

    async def save_to_custom_dir(self) -> None:
        await aios.makedirs(str(_custom_cards_dir), exist_ok=True)
        await self.save(_custom_cards_dir / (self.model_id.normalize() + ".toml"))

    @staticmethod
    async def load_from_path(path: Path) -> "ModelCard":
        async with await open_file(path, "r") as f:
            py = tomlkit.loads(await f.read())
            return ModelCard.model_validate(py)

    # Is it okay that model card.load defaults to network access if the card doesn't exist? do we want to be more explicit here?
    @staticmethod
    async def load(model_id: ModelId) -> "ModelCard":
        if card_cache.get(model_id) is None:
            await card_cache.refresh()
        if (mc := card_cache.get(model_id)) is not None:
            return mc

        mc = await ModelCard.fetch_from_hf(model_id)
        await mc.save_to_custom_dir()
        return mc

    @staticmethod
    async def fetch_from_hf(model_id: ModelId) -> "ModelCard":
        """Fetches storage size and number of layers for a Hugging Face model, returns Pydantic ModelMeta.

        This is a pure fetch — it does NOT save to disk or update the cache.
        Persistence is handled by the event-sourcing layer (worker event handler).
        """
        # TODO: failure if files do not exist
        config_data = await fetch_config_data(model_id)
        num_layers = config_data.layer_count
        mem_size_bytes = await fetch_safetensors_size(model_id)

        return ModelCard(
            model_id=ModelId(model_id),
            storage_size=mem_size_bytes,
            n_layers=num_layers,
            hidden_size=config_data.hidden_size or 0,
            model_type=config_data.model_type,
            supports_tensor=config_data.supports_tensor,
            num_key_value_heads=config_data.num_key_value_heads,
            context_length=config_data.max_position_embeddings,
            tasks=[ModelTask.TextGeneration],
            trust_remote_code=False,
            is_custom=True,
            vision=config_data.vision,
            backends=list(
                Backend
            ),  # all backends — we don't know what an arbitrary HF model supports; let placement gate decide
        )


_LAYER_COUNT_KEYS = (
    "num_hidden_layers",
    "num_layers",
    "n_layer",
    "n_layers",
    "num_decoder_layers",
    "decoder_layers",
)


class ConfigData(BaseModel):
    model_config = {"extra": "ignore"}  # Allow unknown fields

    architectures: list[str] | None = None
    # The checkpoint's own architectures and model_type, not the language model's under
    # text_config.
    checkpoint_architectures: list[str] | None = None
    model_type: str | None = None
    hidden_size: Annotated[int, Field(ge=0)] | None = None
    num_key_value_heads: PositiveInt | None = None
    layer_count: int = Field(validation_alias=AliasChoices(*_LAYER_COUNT_KEYS))
    max_position_embeddings: int = 0
    vision: VisionCardConfig | None = None

    @property
    def supports_tensor(self) -> bool:
        return any(
            architectures is not None
            and len(architectures) == 1
            and architectures[0] in tensor_parallel_architectures()
            for architectures in (self.architectures, self.checkpoint_architectures)
        )

    @model_validator(mode="before")
    @classmethod
    def defer_to_text_config(cls, data: dict[str, Any], info: ValidationInfo):
        # The language model's config: `text_config` in most multimodal checkpoints,
        # `llm_config` in NVIDIA's Nemotron-H Omni ones.
        text_config = data.get("text_config") or data.get("llm_config")
        data["checkpoint_architectures"] = data.get("architectures")
        if text_config is not None:
            for field in [
                "architectures",
                "hidden_size",
                "num_key_value_heads",
                "max_position_embeddings",
                *_LAYER_COUNT_KEYS,
                "layers_block_type",
            ]:
                if (val := text_config.get(field)) is not None:  # pyright: ignore[reportAny]
                    data[field] = val

        # Nemotron-H configs saved by transformers list their blocks instead of counting them.
        block_types = data.get("layers_block_type")
        if isinstance(block_types, list) and not any(
            key in data for key in _LAYER_COUNT_KEYS
        ):
            data["num_hidden_layers"] = len(cast(list[object], block_types))

        vision_config = data.get("vision_config")
        image_token_id = data.get("image_token_id") or data.get(
            "media_placeholder_token_id"
        )
        if vision_config is not None and image_token_id is not None:
            model_type = str(
                data.get("model_type", vision_config.get("model_type", ""))  # pyright: ignore[reportAny]
            )
            assert info.context is not None

            data["vision"] = VisionCardConfig(
                image_token_id=int(image_token_id),  # pyright: ignore[reportAny]
                model_type=model_type,
                weights_repo=info.context["model_id"],  # type: ignore
            )

        return data


async def fetch_config_data(model_id: ModelId) -> ConfigData:
    """Downloads and parses config.json for a model."""
    from exo.download.download_utils import (
        download_file_with_retry,
        resolve_model_dir,
    )

    target_dir = await resolve_model_dir(model_id)
    config_path = await download_file_with_retry(
        model_id,
        "main",
        "config.json",
        target_dir,
        lambda curr_bytes, total_bytes, is_renamed: logger.debug(
            f"Downloading config.json for {model_id}: {curr_bytes}/{total_bytes} ({is_renamed=})"
        ),
    )
    async with aiofiles.open(config_path, "r") as f:
        return ConfigData.model_validate_json(
            await f.read(), context={"model_id": str(model_id)}
        )


async def fetch_safetensors_size(model_id: ModelId) -> Memory:
    """Gets model size from safetensors index or falls back to HF API."""
    from exo.download.download_utils import (
        download_file_with_retry,
        resolve_model_dir,
    )
    from exo.shared.types.worker.downloads import ModelSafetensorsIndex

    target_dir = await resolve_model_dir(model_id)
    index_path = await download_file_with_retry(
        model_id,
        "main",
        "model.safetensors.index.json",
        target_dir,
        lambda curr_bytes, total_bytes, is_renamed: logger.debug(
            f"Downloading model.safetensors.index.json for {model_id}: {curr_bytes}/{total_bytes} ({is_renamed=})"
        ),
    )
    async with aiofiles.open(index_path, "r") as f:
        index_data = ModelSafetensorsIndex.model_validate_json(await f.read())

    metadata = index_data.metadata
    if metadata is not None and metadata.total_size is not None:
        return Memory.from_bytes(metadata.total_size)

    info = model_info(model_id)
    if info.safetensors is None:
        raise ValueError(f"No safetensors info found for {model_id}")
    return Memory.from_bytes(info.safetensors.total)
