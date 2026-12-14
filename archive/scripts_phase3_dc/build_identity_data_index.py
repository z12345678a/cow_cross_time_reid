#!/usr/bin/env python3
"""已弃用：旧版 9_25/9_26 身份数据索引脚本。

旧图库目录已于 2026-12-10 删除：
  data/cow_visual_gallery/
  data/reid_v2/gallery_9_26_confirmed/

本脚本不再读取旧路径，也不再生成 identity_data_index.csv。
现有 outputs/00_audit/identity_data_index.csv 是历史产物，不代表当前页面审核图库。

当前应使用：
  页面审核记录：
    cow_ear_tag_detection/ear_id_candidates/identity_review/decisions/cow_seg_review_decisions.csv
  页面审核图片与实例：
    cow_cross_time_reid/outputs/stage3_seg_review/
  正式 V2 图库：
    cow_cross_time_reid/data/gallery/gallery_manifest.csv
  图库统计：
    scripts/v2_gallery_stats.py
  可视化：
    reports/identity_gallery_viewer/
"""
from __future__ import annotations

import sys


def main() -> int:
    print("build_identity_data_index.py 已弃用：旧图库路径已删除，不再生成旧索引。")
    print("请使用 outputs/stage3_seg_review/ + cow_seg_review_decisions.csv 作为页面审核数据源。")
    print("统计当前 V2 图库请运行：scripts/v2_gallery_stats.py")
    return 2


if __name__ == "__main__":
    sys.exit(main())
