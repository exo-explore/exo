"""Kimi K3.1 Pro vision for MLX: MoonViT-3D tower + patchmergerv2 projector + NaViT processor.

Adapted from ``it-academy/Kimi-K3.1-Pro-MLX`` (``mlx_lm_models/k31_vision.py``, MIT license).
Requires only ``mlx``, ``numpy``, and ``Pillow`` (no PyTorch or ``mlx_vlm``).
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from numpy.typing import NDArray
from PIL import Image

IMAGE_PLACEHOLDER = "<|kimi_image_placeholder|>"
MEDIA_PAD = "<|media_pad|>"

# torch.nn.RMSNorm(dim) without explicit eps uses finfo(float32).eps when upcast.
VIT_NORM_EPS = 1.1920929e-07

DEFAULT_MEDIA_PROC_CFG: dict[str, Any] = {
    "patch_size": 14,
    "merge_kernel_size": 2,
    "in_patch_limit": 4096,
    "patch_limit_on_one_side": 128,
    "image_mean": [0.5, 0.5, 0.5],
    "image_std": [0.5, 0.5, 0.5],
}


@dataclass
class VisionConfig:
    vt_hidden_size: int = 1024
    vt_intermediate_size: int = 4096
    vt_num_hidden_layers: int = 27
    vt_num_attention_heads: int = 12
    qkv_hidden_size: int = 1536
    patch_size: int = 14
    init_pos_emb_height: int = 64
    init_pos_emb_width: int = 64
    init_pos_emb_time: int = 4
    merge_kernel_size: tuple[int, int] = (2, 2)
    mm_hidden_size: int = 1024
    text_hidden_size: int = 7168
    projector_ln_eps: float = 1e-5
    pos_emb_type: str = "divided_fixed"
    pos_emb_interpolation_mode: str = "bilinear"
    merge_type: str = "sd2_tpool"
    mm_projector_type: str = "patchmergerv2"
    norm_type: str = "rmsnorm"
    attn_bias: bool = False
    linear_bias: bool = False
    patch_embed_proj_bias: bool = False

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> VisionConfig:
        filtered = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        if "merge_kernel_size" in filtered:
            mks = cast(Sequence[int], filtered["merge_kernel_size"])
            filtered["merge_kernel_size"] = (int(mks[0]), int(mks[1]))
        cfg = cls(**filtered)
        for key, want in (
            ("pos_emb_type", "divided_fixed"),
            ("merge_type", "sd2_tpool"),
            ("mm_projector_type", "patchmergerv2"),
            ("norm_type", "rmsnorm"),
            ("pos_emb_interpolation_mode", "bilinear"),
        ):
            got = cast(object, getattr(cfg, key))
            if got != want:
                raise NotImplementedError(
                    f"kimi_k31 vision: {key}={got!r} is not supported"
                )
        if cfg.attn_bias or cfg.linear_bias or cfg.patch_embed_proj_bias:
            raise NotImplementedError("kimi_k31 vision: biases are not supported")
        return cfg


def _bilinear(x: mx.array, out_h: int, out_w: int) -> mx.array:
    """``(H, W, C) -> (out_h, out_w, C)`` matching torch ``bilinear, align_corners=False``."""
    in_h, in_w = int(x.shape[0]), int(x.shape[1])
    if (in_h, in_w) == (out_h, out_w):
        return x

    def axis(n_in: int, n_out: int) -> tuple[mx.array, mx.array, mx.array]:
        src = (mx.arange(n_out, dtype=mx.float32) + 0.5) * (n_in / n_out) - 0.5
        src = mx.maximum(src, 0.0)
        i0_f = mx.floor(src)
        frac = src - i0_f
        i0 = i0_f.astype(mx.int32)
        i1 = mx.minimum(i0 + 1, n_in - 1)
        return i0, i1, frac

    h0, h1, fh = axis(in_h, out_h)
    w0, w1, fw = axis(in_w, out_w)
    xf = x.astype(mx.float32)
    fh = fh[:, None, None]
    rows = mx.take(xf, h0, axis=0) * (1 - fh) + mx.take(xf, h1, axis=0) * fh
    fw = fw[None, :, None]
    return mx.take(rows, w0, axis=1) * (1 - fw) + mx.take(rows, w1, axis=1) * fw


def _sincos_1d(dim: int, length: int) -> mx.array:
    omega = 1.0 / (10000.0 ** (np.arange(dim // 2, dtype=np.float32) / (dim / 2.0)))
    out = np.outer(np.arange(length, dtype=np.float32), omega)
    return mx.array(
        np.concatenate([np.sin(out), np.cos(out)], axis=1).astype(np.float32)
    )


class PosEmb(nn.Module):
    """Learnable 2D grid (bilinearly resized per image) + fixed sin-cos time embedding."""

    def __init__(self, cfg: VisionConfig) -> None:
        super().__init__()
        self.weight = mx.zeros(
            (cfg.init_pos_emb_height, cfg.init_pos_emb_width, cfg.vt_hidden_size)
        )
        self._time = _sincos_1d(cfg.vt_hidden_size, cfg.init_pos_emb_time)

    def __call__(
        self, x: mx.array, grids: Sequence[tuple[int, int, int]]
    ) -> mx.array:
        embs: list[mx.array] = []
        for t, h, w in grids:
            e = _bilinear(self.weight, h, w).reshape(h * w, -1)
            if t > 1:
                e = (e[None] + self._time[:t, None]).reshape(t * h * w, -1)
            embs.append(e)
        return x + mx.concatenate(embs).astype(x.dtype)


class PatchEmbed(nn.Module):
    """Conv2d with ``kernel = stride = patch`` over pre-cut ``(L, 3, p, p)`` patches."""

    def __init__(self, cfg: VisionConfig) -> None:
        super().__init__()
        p = cfg.patch_size
        self.proj = nn.Linear(3 * p * p, cfg.vt_hidden_size, bias=False)
        self.pos_emb = PosEmb(cfg)

    def __call__(
        self, patches: mx.array, grids: Sequence[tuple[int, int, int]]
    ) -> mx.array:
        x = patches.reshape(int(patches.shape[0]), -1).astype(self.proj.weight.dtype)
        return self.pos_emb(self.proj(x), grids)


def _rope_angles(
    head_dim: int, grids: Sequence[tuple[int, int, int]]
) -> mx.array:
    """``(L, head_dim/2)`` angles: 2i rotates by ``x * f_i``, 2i+1 by ``y * f_i``."""
    freqs = 1.0 / (
        10000.0
        ** (
            np.arange(0, head_dim, 4)[: head_dim // 4].astype(np.float32) / head_dim
        )
    )
    parts: list[NDArray[np.float32]] = []
    for t, h, w in grids:
        ys, xs = np.meshgrid(
            np.arange(h, dtype=np.float32),
            np.arange(w, dtype=np.float32),
            indexing="ij",
        )
        angles = np.stack(
            [np.outer(xs.reshape(-1), freqs), np.outer(ys.reshape(-1), freqs)],
            axis=-1,
        )
        angles = angles.reshape(h * w, head_dim // 2)
        parts.append(np.tile(angles, (t, 1)))
    return mx.array(np.concatenate(parts).astype(np.float32))


def _rotate(x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
    """Rotate consecutive pairs ``(x[2i], x[2i+1])`` like ``torch.view_as_complex``."""
    xf = x.astype(mx.float32).reshape(*x.shape[:-1], -1, 2)
    a, b = xf[..., 0], xf[..., 1]
    out = mx.stack([a * cos - b * sin, a * sin + b * cos], axis=-1)
    return out.reshape(x.shape).astype(x.dtype)


class MLP2(nn.Module):
    def __init__(self, d: int, hidden: int) -> None:
        super().__init__()
        self.fc0 = nn.Linear(d, hidden, bias=False)
        self.fc1 = nn.Linear(hidden, d, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.fc1(nn.gelu_approx(self.fc0(x)))


class Block(nn.Module):
    def __init__(self, cfg: VisionConfig) -> None:
        super().__init__()
        d, q = cfg.vt_hidden_size, cfg.qkv_hidden_size
        self.heads = cfg.vt_num_attention_heads
        self.head_dim = q // self.heads
        self.norm0 = nn.RMSNorm(d, eps=VIT_NORM_EPS)
        self.norm1 = nn.RMSNorm(d, eps=VIT_NORM_EPS)
        self.wqkv = nn.Linear(d, 3 * q, bias=False)
        self.wo = nn.Linear(q, d, bias=False)
        self.mlp = MLP2(d, cfg.vt_intermediate_size)

    def attend(
        self,
        x: mx.array,
        cos: mx.array,
        sin: mx.array,
        spans: Sequence[tuple[int, int]],
    ) -> mx.array:
        seq_len = int(x.shape[0])
        qkv = self.wqkv(x).reshape(seq_len, 3, self.heads, self.head_dim)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
        q, k = _rotate(q, cos, sin), _rotate(k, cos, sin)
        outs: list[mx.array] = []
        scale = float(self.head_dim**-0.5)
        for s, e in spans:
            o = mx.fast.scaled_dot_product_attention(
                q[s:e].transpose(1, 0, 2)[None],
                k[s:e].transpose(1, 0, 2)[None],
                v[s:e].transpose(1, 0, 2)[None],
                scale=scale,
            )
            outs.append(o[0].transpose(1, 0, 2).reshape(e - s, -1))
        return self.wo(mx.concatenate(outs))

    def __call__(
        self,
        x: mx.array,
        cos: mx.array,
        sin: mx.array,
        spans: Sequence[tuple[int, int]],
    ) -> mx.array:
        x = x + self.attend(self.norm0(x), cos, sin, spans)
        return x + self.mlp(self.norm1(x))


class Encoder(nn.Module):
    def __init__(self, cfg: VisionConfig) -> None:
        super().__init__()
        self.head_dim = cfg.qkv_hidden_size // cfg.vt_num_attention_heads
        self.blocks = [Block(cfg) for _ in range(cfg.vt_num_hidden_layers)]
        self.final_layernorm = nn.RMSNorm(cfg.vt_hidden_size, eps=VIT_NORM_EPS)

    def __call__(
        self, x: mx.array, grids: Sequence[tuple[int, int, int]]
    ) -> mx.array:
        ang = _rope_angles(self.head_dim, grids)[:, None, :]
        cos, sin = mx.cos(ang), mx.sin(ang)
        spans: list[tuple[int, int]] = []
        pos = 0
        for t, h, w in grids:
            spans.append((pos, pos + t * h * w))
            pos += t * h * w
        for block in self.blocks:
            x = block(x, cos, sin, spans)
        return self.final_layernorm(x)


class VisionTower(nn.Module):
    def __init__(self, cfg: VisionConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.patch_embed = PatchEmbed(cfg)
        self.encoder = Encoder(cfg)

    def __call__(
        self, patches: mx.array, grids: Sequence[tuple[int, int, int]]
    ) -> list[mx.array]:
        x = self.encoder(self.patch_embed(patches, grids), grids)
        kh, kw = self.cfg.merge_kernel_size
        out: list[mx.array] = []
        pos = 0
        for t, h, w in grids:
            s = x[pos : pos + t * h * w].reshape(t, h // kh, kh, w // kw, kw, -1)
            s = s.transpose(0, 1, 3, 2, 4, 5).mean(axis=0)
            out.append(s.reshape((h // kh) * (w // kw), -1))
            pos += t * h * w
        return out


class Projector(nn.Module):
    """``patchmergerv2``: Linear -> exact GELU -> Linear -> RMSNorm."""

    def __init__(self, cfg: VisionConfig) -> None:
        super().__init__()
        inner = (
            cfg.mm_hidden_size
            * cfg.merge_kernel_size[0]
            * cfg.merge_kernel_size[1]
        )
        self.proj = nn.Sequential(
            nn.Linear(inner, inner, bias=False),
            nn.GELU(),
            nn.Linear(inner, cfg.text_hidden_size, bias=False),
        )
        self.post_norm = nn.RMSNorm(cfg.text_hidden_size, eps=cfg.projector_ln_eps)

    def __call__(self, x: mx.array) -> mx.array:
        return self.post_norm(self.proj(x))


@dataclass
class KimiImage:
    patches: mx.array  # (t*h*w, 3, p, p) float32, normalized
    grid: tuple[int, int, int]  # (t, h, w) in patches
    num_tokens: int


class KimiVision(nn.Module):
    """Encodes ``KimiImage`` patches into rows in the text embedding space (one per ``<|media_pad|>``)."""

    def __init__(self, cfg: VisionConfig) -> None:
        super().__init__()
        self.vision_tower = VisionTower(cfg)
        self.mm_projector = Projector(cfg)

    def __call__(self, images: Sequence[KimiImage]) -> mx.array:
        feats: list[mx.array] = []
        for im in images:
            merged = self.vision_tower(im.patches, [im.grid])[0]
            feats.append(self.mm_projector(merged))
        return mx.concatenate(feats)

    @staticmethod
    def sanitize(weights: dict[str, mx.array]) -> dict[str, mx.array]:
        out: dict[str, mx.array] = {}
        for k, v in weights.items():
            if not k.startswith(("vision_tower.", "mm_projector.")):
                continue
            if k == "vision_tower.patch_embed.proj.weight" and v.ndim == 4:
                v = v.reshape(int(v.shape[0]), -1)
            elif k.startswith("mm_projector.proj.") and not k.startswith(
                "mm_projector.proj.layers."
            ):
                k = "mm_projector.proj.layers." + k[len("mm_projector.proj.") :]
            out[k] = v
        return out

    @classmethod
    def load(cls, model_path: Path) -> KimiVision:
        """Load vision weights from ``model_path / 'vision'`` or fallback to root checkpoint."""
        vision_dir = model_path / "vision"
        if (vision_dir / "vision_config.json").is_file():
            cfg_raw = cast(
                dict[str, Any],
                json.loads(
                    (vision_dir / "vision_config.json").read_text(encoding="utf-8")
                ),
            )
            shard_files = sorted(vision_dir.glob("vision-*.safetensors"))
        else:
            cfg_path = model_path / "config.json"
            cfg_raw = cast(
                dict[str, Any],
                json.loads(cfg_path.read_text(encoding="utf-8")),
            )
            shard_files = sorted(model_path.glob("vision-*.safetensors"))
            if not shard_files:
                shard_files = sorted(model_path.glob("*.safetensors"))

        nested = cfg_raw.get("vision_config", cfg_raw)
        cfg = VisionConfig.from_dict(cast(dict[str, Any], nested))
        model = cls(cfg)

        weights: dict[str, mx.array] = {}
        for shard in shard_files:
            loaded = cast(dict[str, mx.array], mx.load(str(shard)))
            for k, v in loaded.items():
                if k.startswith(("vision_tower.", "mm_projector.")):
                    weights[k] = v
        if not weights:
            raise FileNotFoundError(
                f"kimi_k31 vision: no vision_tower/mm_projector weights found in {model_path}"
            )
        model.load_weights(list(cls.sanitize(weights).items()), strict=True)
        mx.eval(model.parameters())
        return model


def _navit_resize(
    width: int,
    height: int,
    patch: int,
    merge: int,
    in_patch_limit: int,
    side_limit: int,
    fixed_tokens: int | None,
) -> tuple[int, int, int, int, int]:
    s1 = math.sqrt(
        in_patch_limit / (max(1.0, width // patch) * max(1.0, height // patch))
    )
    s2 = side_limit * patch / width
    s3 = side_limit * patch / height
    scale = min(1.0, s1, s2, s3)
    new_w, new_h = max(1, int(width * scale)), max(1, int(height * scale))
    new_w, new_h = min(new_w, side_limit * patch), min(new_h, side_limit * patch)
    factor = merge * patch
    pad_h = (factor - new_h % factor) % factor
    pad_w = (factor - new_w % factor) % factor
    if fixed_tokens is not None:
        n = fixed_tokens
    else:
        n = ((new_h + pad_h) // factor) * ((new_w + pad_w) // factor)
    return n, new_w, new_h, pad_w, pad_h


class KimiK31ImageProcessor:
    """NaViT image pre-processor for Kimi K3.1 Pro."""

    image_token: str = MEDIA_PAD

    def __init__(self, media_proc_cfg: dict[str, Any]) -> None:
        self.cfg = media_proc_cfg

    @classmethod
    def from_model_path(cls, model_path: Path) -> KimiK31ImageProcessor:
        for candidate in (
            model_path / "vision" / "preprocessor_config.json",
            model_path / "preprocessor_config.json",
        ):
            if candidate.is_file():
                raw = cast(
                    dict[str, Any],
                    json.loads(candidate.read_text(encoding="utf-8")),
                )
                nested = raw.get("media_proc_cfg", raw)
                return cls(cast(dict[str, Any], nested))
        return cls(dict(DEFAULT_MEDIA_PROC_CFG))

    def preprocess(
        self, image: Image.Image | NDArray[np.uint8]
    ) -> tuple[KimiImage, int, int]:
        pil_img = (
            Image.fromarray(image) if isinstance(image, np.ndarray) else image
        ).convert("RGB")
        w, h = pil_img.size
        c = self.cfg
        p = int(cast(int, c["patch_size"]))
        m = int(cast(int, c["merge_kernel_size"]))
        in_patch_limit = int(cast(int, c["in_patch_limit"]))
        side_limit = int(cast(int, c["patch_limit_on_one_side"]))
        raw_fixed = c.get("fixed_output_tokens")
        fixed_tokens = int(cast(int, raw_fixed)) if raw_fixed is not None else None

        n, nw, nh, pw, ph = _navit_resize(
            w, h, p, m, in_patch_limit, side_limit, fixed_tokens
        )
        arr = np.asarray(
            pil_img.resize((nw, nh), resample=Image.Resampling.BICUBIC)
        )
        arr = np.pad(arr, ((0, ph), (0, pw), (0, 0)), mode="constant", constant_values=0)
        x = (arr / 255.0).astype(np.float32)
        mean = np.array(cast(Sequence[float], c["image_mean"]), dtype=np.float32)
        std = np.array(cast(Sequence[float], c["image_std"]), dtype=np.float32)
        x -= mean
        x *= (1.0 / std).astype(np.float32)
        grid_h, grid_w = x.shape[0] // p, x.shape[1] // p
        patches = (
            x.reshape(1, grid_h, p, grid_w, p, 3)
            .transpose(0, 1, 3, 5, 2, 4)
            .reshape(-1, 3, p, p)
        )
        return KimiImage(mx.array(patches), (1, grid_h, grid_w), n), w, h

    @staticmethod
    def image_prompt(w: int, h: int, n: int) -> str:
        return (
            f"<|media_begin|>image {w}x{h}<|media_content|>"
            + MEDIA_PAD * n
            + "<|media_end|>"
        )

    def expand_placeholders(
        self, text: str, images: Sequence[Image.Image | NDArray[np.uint8]]
    ) -> tuple[str, list[KimiImage]]:
        parts = text.split(IMAGE_PLACEHOLDER)
        if len(parts) - 1 != len(images):
            raise ValueError(
                f"{len(parts) - 1} image placeholders for {len(images)} images"
            )
        out: list[str] = [parts[0]]
        pix: list[KimiImage] = []
        for image, part in zip(images, parts[1:], strict=True):
            im, w, h = self.preprocess(image)
            out.append(self.image_prompt(w, h, im.num_tokens))
            out.append(part)
            pix.append(im)
        return "".join(out), pix
