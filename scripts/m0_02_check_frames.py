#!/usr/bin/env python3
"""【迁移期存根 DEPRECATED】M0-2 步骤1：抽帧完整性检查

状态：已由 scripts/03_check_dataset.py 取代（P5 完成工程独立化）。
本文件仅保留历史入口位置，不再执行检查，也不再引用任何旧项目路径。

替代命令：
    python scripts/03_check_dataset.py
"""
from __future__ import annotations

import sys

MESSAGE = (
    "[DEPRECATED] scripts/m0_02_check_frames.py 已停止维护。\n"
    "  已迁移至: python scripts/03_check_dataset.py\n"
    "  新脚本只读取 data/manifests/images_manifest.csv 与 data/images/，\n"
    "  不访问旧项目，不覆盖历史 frames_audit.*。"
)


def main() -> int:
    print(MESSAGE, file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
