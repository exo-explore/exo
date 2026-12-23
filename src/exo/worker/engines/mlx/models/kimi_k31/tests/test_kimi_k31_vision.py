import mlx.core as mx
import numpy as np
from PIL import Image

from exo.worker.engines.mlx.models.kimi_k31.encoding import IMAGE_PLACEHOLDER
from exo.worker.engines.mlx.models.kimi_k31.model import Model, ModelArgs
from exo.worker.engines.mlx.models.kimi_k31.vision import (
    MEDIA_PAD,
    KimiK31ImageProcessor,
    KimiVision,
    VisionConfig,
)
from exo.worker.engines.mlx.vision import create_vision_embeddings


def _tiny_vision_cfg() -> VisionConfig:
    return VisionConfig(
        vt_hidden_size=16,
        vt_intermediate_size=32,
        vt_num_hidden_layers=2,
        vt_num_attention_heads=2,
        qkv_hidden_size=16,
        patch_size=4,
        init_pos_emb_height=4,
        init_pos_emb_width=4,
        init_pos_emb_time=2,
        merge_kernel_size=(2, 2),
        mm_hidden_size=16,
        text_hidden_size=32,
    )


def test_kimi_vision_forward_and_sanitize() -> None:
    cfg = _tiny_vision_cfg()
    vis = KimiVision(cfg)
    mx.eval(vis.parameters())

    proc = KimiK31ImageProcessor(
        {
            "patch_size": 4,
            "merge_kernel_size": 2,
            "in_patch_limit": 64,
            "patch_limit_on_one_side": 8,
            "image_mean": [0.5, 0.5, 0.5],
            "image_std": [0.5, 0.5, 0.5],
        }
    )
    img = Image.fromarray(np.zeros((16, 24, 3), dtype=np.uint8))
    prompt_out, kimi_images = proc.expand_placeholders(
        f"Describe {IMAGE_PLACEHOLDER} please.", [img]
    )

    assert len(kimi_images) == 1
    n_tok = kimi_images[0].num_tokens
    assert n_tok == (16 // 8) * (24 // 8)
    assert prompt_out == (
        f"Describe <|media_begin|>image 24x16<|media_content|>{MEDIA_PAD * n_tok}<|media_end|> please."
    )

    feats = vis(kimi_images)
    mx.eval(feats)
    assert feats.shape == (n_tok, cfg.text_hidden_size)

    raw_weights = {
        "vision_tower.patch_embed.proj.weight": mx.zeros((16, 3, 4, 4)),
        "mm_projector.proj.0.weight": mx.zeros((64, 64)),
        "mm_projector.proj.2.weight": mx.zeros((32, 64)),
        "language_model.ignored": mx.zeros((1,)),
    }
    sanitized = KimiVision.sanitize(raw_weights)
    assert sanitized["vision_tower.patch_embed.proj.weight"].shape == (16, 48)
    assert "mm_projector.proj.layers.0.weight" in sanitized
    assert "mm_projector.proj.layers.2.weight" in sanitized
    assert "language_model.ignored" not in sanitized


def test_create_vision_embeddings_injects_media_pad_rows() -> None:
    args = ModelArgs.from_dict(
        {
            "model_type": "kimi_k31",
            "text_config": {
                "vocab_size": 128,
                "hidden_size": 32,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 4,
                "intermediate_size": 64,
                "attn_res_block_size": 2,
                "q_lora_rank": 16,
                "kv_lora_rank": 16,
                "qk_nope_head_dim": 8,
                "qk_rope_head_dim": 8,
                "v_head_dim": 8,
                "mla_use_nope": True,
                "mla_use_output_gate": True,
                "first_k_dense_replace": 2,
                "linear_attn_config": {
                    "kda_layers": [1],
                    "num_heads": 4,
                    "head_dim": 8,
                    "short_conv_kernel_size": 4,
                    "use_full_rank_gate": True,
                },
                "dsa_config": {
                    "dsa_layers": [2],
                    "index_topk": 4,
                    "index_head_dim": 8,
                    "index_num_heads": 2,
                },
            },
        }
    )
    model = Model(args)
    mx.eval(model.parameters())

    image_token_id = 100
    prompt_tokens = mx.array([1, image_token_id, image_token_id, 2], dtype=mx.int32)
    image_features = mx.ones((2, 32), dtype=mx.float32) * 7.5
    embs = create_vision_embeddings(
        model, prompt_tokens, image_features, image_token_id
    )
    mx.eval(embs)
    assert embs.shape == (1, 4, 32)
    assert mx.allclose(embs[0, 1:3, :], image_features, atol=1e-5).item()
