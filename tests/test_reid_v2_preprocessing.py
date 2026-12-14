#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ReID V2 预处理单元测试（可直接 python 运行，也兼容 pytest）。"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cow_reid.features import (  # noqa: E402  (P2 migrated from ctreid.reid_v2.preprocessing)
    PreprocessConfig, compose_white, prepare_ab, preprocess_paths, read_mask,
)

CFG = PreprocessConfig(image_size=8)


def _write_rgba(path: Path) -> None:
    """RGB 背景为黑色，Alpha 仅中心 4x4 为 255：模拟 9_25 masked_crops。"""
    rgba = np.zeros((8, 8, 4), dtype=np.uint8)
    rgba[2:6, 2:6, :3] = (10, 20, 30)
    rgba[2:6, 2:6, 3] = 255
    assert cv2.imwrite(str(path), rgba)


def test_alpha_is_mask_and_rgb_background_is_ignored() -> None:
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "rgba.png"
        _write_rgba(p)
        mask = read_mask(p)
        assert mask.shape == (8, 8)
        assert mask[0, 0] == 0 and mask[6, 6] == 0
        assert mask[3, 3] == 255

        rgb = np.full((8, 8, 3), 7, dtype=np.uint8)
        out = compose_white(rgb, mask)
        assert tuple(out[0, 0]) == (255, 255, 255)
        assert tuple(out[3, 3]) == (7, 7, 7)


def test_masked_rgb_with_three_channels_is_not_trusted() -> None:
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        original = td / "orig.png"
        mask = td / "mask.png"
        cv2.imwrite(str(original), np.full((8, 8, 3), (5, 9, 13), dtype=np.uint8))
        m = np.zeros((8, 8), dtype=np.uint8)
        m[2:6, 2:6] = 255
        cv2.imwrite(str(mask), m)
        a, b, mm = prepare_ab(original, mask, CFG)
        assert a.shape == b.shape == (8, 8, 3)
        assert mm.shape == (8, 8)
        assert tuple(b[0, 0]) == (255, 255, 255)
        assert tuple(b[3, 3]) == (13, 9, 5)  # RGB 顺序
        assert preprocess_paths(original, mask, "A", CFG).shape == (3, 8, 8)
        assert preprocess_paths(original, mask, "B", CFG).shape == (3, 8, 8)


if __name__ == "__main__":
    test_alpha_is_mask_and_rgb_background_is_ignored()
    test_masked_rgb_with_three_channels_is_not_trusted()
    print("preprocessing tests passed")
