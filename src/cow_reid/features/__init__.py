"""ReID 特征提取与预处理。

迁移来源: ctreid.reid_v2.preprocessing（P2 统一收敛）。
所有公开符号保持与原实现完全一致。
"""
from cow_reid.features.preprocessing import (
    PreprocessConfig,
    read_mask,
    save_rgb,
    save_mask,
    compose_white,
    fit_image,
    prepare_ab,
    preprocess_paths,
)

__all__ = [
    "PreprocessConfig",
    "read_mask",
    "save_rgb",
    "save_mask",
    "compose_white",
    "fit_image",
    "prepare_ab",
    "preprocess_paths",
]
