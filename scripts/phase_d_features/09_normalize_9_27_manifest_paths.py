#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把 gallery_manifest.csv 中 9_27 行的绝对路径统一成项目相对路径。

9_25/9_26 历史行本来就是相对路径；9_27 首次追加写成了绝对路径，
导致浏览页按相对路径拼接时 URL 失效。此脚本只改 9_27 行的路径列。
"""

import csv
from pathlib import Path

PROJECT = Path("/data1/cow_multiview_new/cow_cross_time_reid")
MANIFEST = PROJECT / "data/gallery/gallery_manifest.csv"
PATH_COLS = [
    "source_instances_csv", "source_decision_csv", "source_stage3_folder",
    "source_crop_path", "crop_path", "mask_path", "overlay_reference_path",
    "masked_white_reference_path", "target_mask_visual_reference_path",
]


def rel(v: str) -> str:
    if not v:
        return v
    q = Path(v)
    if q.is_absolute():
        try:
            return str(q.relative_to(PROJECT))
        except ValueError:
            return v
    return v


def main() -> None:
    with MANIFEST.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
        fields = list(rows[0].keys())
    n = 0
    for r in rows:
        if r["date_label"] != "9_27":
            continue
        changed = False
        for c in PATH_COLS:
            new = rel(r.get(c, ""))
            if new != r.get(c, ""):
                r[c] = new
                changed = True
        if changed:
            n += 1
    with MANIFEST.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"已规范化 {n} 行 9_27 路径，总行数 {len(rows)}")


if __name__ == "__main__":
    main()
