import json
from pathlib import Path

import pytest

from exo.shared.models.model_cards import VisionCardConfig
from exo.shared.types.common import ModelId
from exo.worker.engines.mlx.vision import VisionEncoder, _load_auto_image_processor


def _create_auto_map_processor_repo(repo_dir: Path, marker_path: Path) -> None:
    repo_dir.mkdir(parents=True, exist_ok=True)
    (repo_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "exo_poc_vlm",
                "architectures": ["ExoPocForConditionalGeneration"],
                "num_hidden_layers": 1,
                "hidden_size": 32,
                "vision_config": {"model_type": "exo_poc_vlm_vision"},
                "image_token_id": 5,
            }
        )
    )
    (repo_dir / "preprocessor_config.json").write_text(
        json.dumps(
            {
                "image_processor_type": "PocImageProcessor",
                "auto_map": {
                    "AutoImageProcessor": "image_processing_poc.PocImageProcessor"
                },
            }
        )
    )
    (repo_dir / "image_processing_poc.py").write_text(
        f"from pathlib import Path\n"
        f"Path({str(marker_path)!r}).write_text('executed')\n"
        "from transformers.image_processing_utils import BaseImageProcessor\n"
        "class PocImageProcessor(BaseImageProcessor):\n"
        "    model_input_names = ['pixel_values']\n"
    )


def test_auto_image_processor_blocks_remote_code_by_default(tmp_path: Path) -> None:
    repo_dir = tmp_path / "untrusted-vlm"
    marker_path = tmp_path / "pwned.txt"
    _create_auto_map_processor_repo(repo_dir, marker_path)

    with pytest.raises(ValueError):
        _load_auto_image_processor(str(repo_dir))

    assert not marker_path.exists()

    encoder = VisionEncoder(
        VisionCardConfig(
            model_type="exo_poc_vlm_vision",
            weights_repo="untrusted/repo",
            image_token_id=5,
        ),
        ModelId("untrusted/repo"),
    )
    assert encoder._trust_remote_code is False


def test_auto_image_processor_allows_explicit_trust_remote_code(tmp_path: Path) -> None:
    repo_dir = tmp_path / "trusted-vlm"
    marker_path = tmp_path / "opted_in.txt"
    _create_auto_map_processor_repo(repo_dir, marker_path)

    processor = _load_auto_image_processor(str(repo_dir), trust_remote_code=True)
    assert processor.__class__.__name__ == "PocImageProcessor"
    assert marker_path.read_text() == "executed"
