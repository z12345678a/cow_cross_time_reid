#!/usr/bin/env python3
"""【迁移期存根 DEPRECATED】M0-2 步骤2：奶牛身体标注样本抽样

状态：已由 scripts/04_select_annotation.py 取代（P5 完成工程独立化）。
本文件仅保留历史入口位置，不再执行抽样，也不再引用任何旧项目路径。

替代命令：
    python scripts/04_select_annotation.py --out-dir data/annotations/cow_body_val --preview
"""
from __future__ import annotations

import sys

MESSAGE = (
    "[DEPRECATED] scripts/m0_03_select_cow_annotation.py 已停止维护。\n"
    "  已迁移至: python scripts/04_select_annotation.py --out-dir <目录> [--preview]\n"
    "  新脚本只读取 data/manifests/images_manifest.csv 与 data/images/，\n"
    "  权重取自 configs/models/cow_det.yaml 并校验 SHA256。"
)


def main() -> int:
    print(MESSAGE, file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
