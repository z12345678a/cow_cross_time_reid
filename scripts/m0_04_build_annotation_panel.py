#!/usr/bin/env python3
"""【迁移期存根 DEPRECATED】M0-2 步骤3：人工标注材料生成

状态：已并入 scripts/04_select_annotation.py --preview（P5 完成工程独立化）。
本文件仅保留历史入口位置，不再生成材料。

替代命令：
    python scripts/04_select_annotation.py --out-dir <目录> --preview
"""
from __future__ import annotations

import sys

MESSAGE = (
    "[DEPRECATED] scripts/m0_04_build_annotation_panel.py 已停止维护。\n"
    "  已并入: python scripts/04_select_annotation.py --out-dir <目录> --preview\n"
    "  预览面板逻辑位于 src/cow_reid/datasets/selection.py::build_preview。"
)


def main() -> int:
    print(MESSAGE, file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
