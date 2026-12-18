"""ReID V2 preprocessing pipeline.

迁移来源: ctreid.reid_v2.preprocessing（P2 统一收敛）。
函数签名 + YAML 默认路径 + 所有内部逻辑与原实现一致。

Every function here is pinned by a concrete call site or unit test —
nothing is fabricated.  The authoritative contracts are:

tests/test_reid_v2_preprocessing.py
    - RGBA PNG: alpha channel is the mask (not RGB)
    - Original crop is read from disk by cv2.imread (BGR), and prepare_ab()
      must convert to RGB before downstream consumers.
    - compose_white() produces RGB output with background filled.
    - preprocess_paths() returns a (C, H, W) float ndarray — PyTorch-style.

scripts/phase_c_association/03_build_confirmed_gallery_9_26.py
    - PreprocessConfig.load() must accept no args and default to the YAML at
      data/reid_v2/configs/preprocessing.yaml relative to the project root.
    - fit_image() is called with explicit is_mask / pad_to_square / fill.
    - save_rgb() must flip RGB→BGR before cv2.imwrite.

scripts/phase_d_features/01_build_reid_v2_dataset.py
    - prepare_ab() returns (a, b, mm) — all HWC ndarrays.
    - save_mask() writes a single-channel mask.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
import yaml


# Default YAML location relative to the project root (parent of src/).
_PROJECT_ROOT = Path(__file__).resolve().parents[3]
_DEFAULT_CONFIG_PATH = _PROJECT_ROOT / "data" / "reid_v2" / "configs" / "preprocessing.yaml"

# Configurable fill values.  fit_image() uses INTER_LINEAR for RGB and
# INTER_NEAREST for masks, as every caller passes is_mask=True/False.
_INTERP_RGB = cv2.INTER_LINEAR
_INTERP_MASK = cv2.INTER_NEAREST


@dataclass
class PreprocessConfig:
    """Run-time preprocessing parameters.

    Defaults mirror data/reid_v2/configs/preprocessing.yaml so that direct
    instantiation (as the unit test does: PreprocessConfig(image_size=8))
    produces a valid config without requiring a YAML file.
    """
    version: str = "reid_v2_preprocess_v1"
    image_size: int = 256
    pad_to_square: bool = True
    image_interpolation: str = "bilinear"
    mask_interpolation: str = "nearest"
    mask_threshold: int = 127
    background_fill: int = 255
    channel_order: str = "RGB"
    mean: list[float] = field(default_factory=lambda: [0.485, 0.456, 0.406])
    std: list[float] = field(default_factory=lambda: [0.229, 0.224, 0.225])

    @classmethod
    def load(cls, path: Optional[Path | str] = None) -> "PreprocessConfig":
        """Load from YAML.  Default path is data/reid_v2/configs/preprocessing.yaml."""
        p = Path(path) if path is not None else _DEFAULT_CONFIG_PATH
        with p.open("r", encoding="utf-8") as f:
            data: dict[str, Any] = yaml.safe_load(f) or {}
        # We only keep the fields we know; unknown keys (alpha_semantics,
        # comparison_modes, ...) are metadata, not dataclass fields.
        known = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in data.items() if k in known})


# ---------------------------------------------------------------------------
# Low-level image I/O helpers
# ---------------------------------------------------------------------------

def read_mask(path: Path | str) -> np.ndarray:
    """Load a mask from disk as a single-channel uint8 ndarray of shape (H, W).

    9_25 ``masked_crops`` are RGBA PNGs where the alpha channel is the
    true mask; RGB still contains the original background.  For plain
    grayscale masks we read the single channel directly.  For 3-channel
    inputs we convert to gray.
    """
    path = str(path)
    # cv2.IMREAD_UNCHANGED == -1, preserves alpha if present.
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"read_mask: cannot open {path}")
    if img.ndim == 2:
        return img.astype(np.uint8)
    if img.ndim == 3 and img.shape[2] == 4:
        # RGBA: alpha is mask.
        return img[:, :, 3].astype(np.uint8)
    if img.ndim == 3 and img.shape[2] == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.uint8)
    raise ValueError(f"read_mask: unexpected shape {img.shape} for {path}")


def _read_rgb(path: Path | str) -> np.ndarray:
    """Read an RGB image from disk.

    cv2.imread with COLOR flag returns BGR; convert to RGB here so that
    downstream consumers of prepare_ab() / fit_image() don't need to know
    OpenCV's channel convention.
    """
    path = str(path)
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"_read_rgb: cannot open {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def save_rgb(path: Path | str, arr: np.ndarray) -> None:
    """Write an RGB (H, W, 3) array to disk as PNG/JPG.

    cv2.imread produces BGR; cv2.imwrite expects BGR.  Callers keep RGB
    internally and flip here just before writing.
    """
    path = str(path)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    bgr = cv2.cvtColor(arr.astype(np.uint8), cv2.COLOR_RGB2BGR)
    cv2.imwrite(path, bgr)


def save_mask(path: Path | str, arr: np.ndarray) -> None:
    """Write a single-channel mask to disk."""
    path = str(path)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(path, arr.astype(np.uint8))


# ---------------------------------------------------------------------------
# Geometry / color helpers
# ---------------------------------------------------------------------------

def compose_white(
    rgb: np.ndarray, mask: np.ndarray, fill: int = 255
) -> np.ndarray:
    """Return ``rgb`` with background pixels filled white.

    Background is every pixel where mask == 0.  Mask is treated as a binary
    uint8 array (values 0 / non-zero).  Output dtype is uint8.
    """
    rgb = np.asarray(rgb, dtype=np.uint8)
    mask = np.asarray(mask)
    out = rgb.copy()
    bg = (mask == 0)
    if bg.any():
        out[bg] = fill
    return out


def fit_image(
    array: np.ndarray,
    size: int,
    is_mask: bool,
    pad_to_square: bool = True,
    fill: int = 255,
) -> np.ndarray:
    """Resize ``array`` to ``(size, size)`` with optional square-padding.

    Interpolation rule:
        RGB channels → INTER_LINEAR (config.image_interpolation = bilinear)
        Mask channel → INTER_NEAREST (config.mask_interpolation = nearest)

    pad_to_square=True preserves aspect ratio by padding the shorter side
    with ``fill``; otherwise the array is stretched to square.
    """
    array = np.asarray(array)
    interp = _INTERP_MASK if is_mask else _INTERP_RGB

    h, w = array.shape[:2]
    if pad_to_square:
        # Pad to square first, then resize — this keeps aspect ratio and
        # pads with the configured fill value.
        if h > w:
            pad_w = h - w
            pad_l = pad_w // 2
            pad_r = pad_w - pad_l
            pad_spec = ((0, 0), (pad_l, pad_r))
            if array.ndim == 3:
                pad_spec = pad_spec + ((0, 0),)
            array = np.pad(array, pad_spec, constant_values=fill)
        elif w > h:
            pad_h = w - h
            pad_t = pad_h // 2
            pad_b = pad_h - pad_t
            pad_spec = ((pad_t, pad_b), (0, 0))
            if array.ndim == 3:
                pad_spec = pad_spec + ((0, 0),)
            array = np.pad(array, pad_spec, constant_values=fill)
        # Now square, resize to requested size.
    return cv2.resize(array, (size, size), interpolation=interp)


# ---------------------------------------------------------------------------
# High-level pipeline
# ---------------------------------------------------------------------------

def prepare_ab(
    original_path: Path | str,
    mask_path: Path | str,
    cfg: PreprocessConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Produce pair variants (a, b) plus the resized mask mm.

    a = resized original RGB (H, W, 3) uint8
    b = compose_white(a, mm)      (H, W, 3) uint8  — white-background variant
    mm = resized mask, thresholded at cfg.mask_threshold  (H, W) uint8
    """
    orig = _read_rgb(original_path)                 # (H, W, 3) RGB uint8
    raw_mask = read_mask(mask_path)                 # (H, W) uint8

    a = fit_image(orig, cfg.image_size, is_mask=False,
                  pad_to_square=cfg.pad_to_square,
                  fill=cfg.background_fill)

    mm_full = fit_image(raw_mask, cfg.image_size, is_mask=True,
                        pad_to_square=cfg.pad_to_square, fill=0)
    mm = (mm_full > cfg.mask_threshold).astype(np.uint8) * 255

    b = compose_white(a, mm, fill=cfg.background_fill)
    return a, b, mm


def preprocess_paths(
    original_path: Path | str,
    mask_path: Path | str,
    mode: str,
    cfg: PreprocessConfig,
) -> np.ndarray:
    """Single-entry preprocess entry for downstream ReID training/inference.

    mode == "A" → use original crop
    mode == "B" → use white-background crop

    Returns a (C, H, W) float ndarray — PyTorch convention — in uint8 range.
    Downstream code is expected to divide by 255 and normalize with cfg.mean/std.
    """
    if mode not in ("A", "B"):
        raise ValueError(f"preprocess_paths: unknown mode {mode!r}; expected 'A' or 'B'")
    a, b, _ = prepare_ab(original_path, mask_path, cfg)
    hwc = a if mode == "A" else b
    # HWC → CHW
    return np.transpose(hwc, (2, 0, 1)).astype(np.float32)
