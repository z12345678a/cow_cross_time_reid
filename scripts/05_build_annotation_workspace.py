#!/usr/bin/env python3
"""P3：建立奶牛身体标注工作区（硬链接，不复制图片，不引用旧项目）。

数据源唯一：data/images/{video}/frame_XXXXXX.jpg
标注真值唯一：data/annotations/cow_body/v1/labels/
工作区图片：data/annotations/cow_body/v1/images/（指向 data/images 的硬链接）
"""
from __future__ import annotations

import argparse
import os
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from cow_reid.config import load_config  # noqa: E402
from cow_reid.io.manifest import read_csv, sha256_file, write_csv  # noqa: E402

FIELDS = [
    "sample_id", "video", "frame_index", "timestamp_s", "split",
    "category", "category_cn", "n_cows_pred", "max_iomin_pred", "edge_boxes_pred",
    "image_rel_path", "workspace_rel_path", "label_rel_path",
    "label_status", "match_status", "match_note",
]


def main() -> int:
    ap = argparse.ArgumentParser(description="建立奶牛身体标注工作区")
    ap.add_argument("--samples", default=str(PROJECT_ROOT / "data/annotations/cow_body_val/sample_manifest.csv"))
    ap.add_argument("--images-manifest", default=str(PROJECT_ROOT / "data/manifests/images_manifest.csv"))
    ap.add_argument("--out-dir", default=str(PROJECT_ROOT / "data/annotations/cow_body/v1"))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    ws_images = out_dir / "images"
    labels_dir = out_dir / "labels"

    samples = read_csv(args.samples)
    image_index = {
        (r["video"], int(r["frame_index"])): r for r in read_csv(args.images_manifest)
    }

    split_of: dict[str, str] = {}
    for split, names in load_config("configs/datasets/cows_2026.yaml").get("splits").items():
        for n in names:
            split_of[n] = split

    if not args.dry_run:
        ws_images.mkdir(parents=True, exist_ok=True)
        labels_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    unmatched: list[str] = []
    seen: Counter = Counter()
    linked = skipped = 0

    for s in samples:
        video, frame = s["video"], int(s["frame_index"])
        seen[(video, frame)] += 1
        name = Path(s["dst_image"]).name
        src_rel = f"data/images/{video}/frame_{frame:06d}.jpg"
        src = PROJECT_ROOT / src_rel
        dst = ws_images / name

        idx = image_index.get((video, frame))
        note = ""
        status = "matched"

        if seen[(video, frame)] > 1:
            status, note = "unmatched", "样本清单内重复 (video, frame)"
        elif idx is None:
            status, note = "unmatched", "images_manifest 中无对应记录"
        elif not src.is_file():
            status, note = "unmatched", "data/images 中图片缺失"
        elif Path(s["dst_image"]).is_file() and sha256_file(Path(s["dst_image"])) != idx["sha256"]:
            status, note = "unmatched", "旧标注图与 data/images 同帧图片内容不一致"
        elif sha256_file(src) != idx["sha256"]:
            status, note = "unmatched", "data/images 图片与清单 SHA256 不一致"

        if status == "unmatched":
            unmatched.append(f"{name}: {note}")
            rows.append({
                "sample_id": s["sample_id"], "video": video, "frame_index": frame,
                "timestamp_s": s["timestamp_s"], "split": split_of.get(video, ""),
                "category": s["category"], "category_cn": s["category_cn"],
                "n_cows_pred": s["n_cows_pred"], "max_iomin_pred": s["max_iomin_pred"],
                "edge_boxes_pred": s["edge_boxes_pred"],
                "image_rel_path": src_rel, "workspace_rel_path": "", "label_rel_path": "",
                "label_status": "unlabeled", "match_status": status, "match_note": note,
            })
            continue

        if not args.dry_run:
            if dst.exists():
                same = os.stat(dst).st_ino == os.stat(src).st_ino
                if not same:
                    status, note = "unmatched", "工作区同名文件已存在且不是同一 inode"
                    unmatched.append(f"{name}: {note}")
                else:
                    skipped += 1
            else:
                os.link(src, dst)
                linked += 1

        rows.append({
            "sample_id": s["sample_id"], "video": video, "frame_index": frame,
            "timestamp_s": s["timestamp_s"], "split": split_of.get(video, ""),
            "category": s["category"], "category_cn": s["category_cn"],
            "n_cows_pred": s["n_cows_pred"], "max_iomin_pred": s["max_iomin_pred"],
            "edge_boxes_pred": s["edge_boxes_pred"],
            "image_rel_path": src_rel,
            "workspace_rel_path": f"data/annotations/cow_body/v1/images/{name}",
            "label_rel_path": f"data/annotations/cow_body/v1/labels/{Path(name).stem}.json",
            "label_status": "unlabeled", "match_status": status, "match_note": note,
        })

    if not args.dry_run:
        write_csv(out_dir / "task_manifest.csv", rows, FIELDS)

    matched = sum(1 for r in rows if r["match_status"] == "matched")
    print(f"样本总数: {len(rows)}  匹配成功: {matched}  失败: {len(unmatched)}")
    print(f"新建硬链接: {linked}  已存在跳过: {skipped}")
    print("各视频:", dict(Counter(r["video"] for r in rows if r["match_status"] == "matched")))
    print("场景:", dict(Counter(r["category"] for r in rows if r["match_status"] == "matched")))
    if unmatched:
        print("\n未匹配明细:")
        for u in unmatched:
            print("  -", u)
    return 0 if not unmatched else 1


if __name__ == "__main__":
    raise SystemExit(main())
