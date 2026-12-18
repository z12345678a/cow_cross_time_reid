#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""按 Ear ID 重组身份图库（第二轮：执行）。

只做三件事：
1. 在 data/identity_gallery/<EarID>/ 下建立 crops/、masks/ 相对软链；
2. 为每个 Ear ID 生成 manifest.csv；
3. 备份并重建根 index.csv，另生成 index_excluded.csv。

不移动/复制/删除任何图片与 Mask，不改 gallery、身份表、审核记录、by_observation。
"""
from __future__ import annotations

import csv
import os
import shutil
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

PROJ = Path("/data1/cow_multiview_new/cow_cross_time_reid")
DATA = PROJ / "data"
IG = DATA / "identity_gallery"
GAL = DATA / "gallery/gallery_manifest.csv"
IDX = IG / "index.csv"
TS = datetime.now().strftime("%Y%m%d_%H%M%S")

FIELDS = ["image_id", "observation_id", "date_label", "ear_id", "grade", "review_decision",
          "track_id", "frame_id", "video_id", "crop_path", "mask_path", "mask_reliable",
          "pose_estimate", "pose_angle_deg", "crop_sha256", "mask_sha256",
          "source_stage3_folder", "link_image", "link_mask"]
EXC_FIELDS = ["image_id", "ear_id", "observation_id", "date_label", "video_date",
              "review_decision", "review_status", "visual_grade", "exclusion_reason",
              "source_crop_path", "source_mask_path", "crop_sha256", "source_stage3_folder"]


def rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, data: list[dict], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(data)


def ensure_link(link: Path, target_abs: Path) -> str:
    """建立相对软链，幂等；遇到真实文件则中止。"""
    link.parent.mkdir(parents=True, exist_ok=True)
    rel = os.path.relpath(target_abs, link.parent)
    if link.is_symlink():
        if os.path.realpath(link) == str(target_abs):
            return "kept"
        link.unlink()
        os.symlink(rel, link)
        return "updated"
    if link.exists():
        raise RuntimeError(f"目标已存在且不是软链，拒绝覆盖: {link}")
    os.symlink(rel, link)
    return "created"


def main() -> int:
    gal = {r["image_id"]: r for r in rows(GAL)}
    idx = rows(IDX)
    approved = list(idx)
    excluded = [r for r in rows(GAL) if r["review_status"] != "approved"]

    # 1) 只读预检
    for r in approved:
        g = gal.get(r["image_id"])
        if g is None:
            raise RuntimeError(f"index 记录不在 gallery: {r['image_id']}")
        if not (PROJ / g["crop_path"]).is_file():
            raise RuntimeError(f"crop 缺失: {g['crop_path']}")
        if r["grade"] == "A" and not (PROJ / g["mask_path"]).is_file():
            raise RuntimeError(f"A 级 mask 缺失: {g['mask_path']}")

    # 2) 备份现有 index
    backup = IG / f"index.csv.bak_pre_earid_{TS}"
    shutil.copy2(IDX, backup)

    # 3) 建软链
    stats = defaultdict(int)
    new_index: list[dict] = []
    per_ear: dict[str, list[dict]] = defaultdict(list)
    for r in sorted(approved, key=lambda x: (x["ear_id"], x["date_label"], x["image_id"])):
        g = gal[r["image_id"]]
        ear, date = r["ear_id"], r["date_label"]
        crop_link = IG / ear / "crops" / date / f"{r['image_id']}.jpg"
        stats[ensure_link(crop_link, (PROJ / g["crop_path"]).resolve())] += 1
        mask_link = None
        if r["grade"] == "A":
            mask_link = IG / ear / "masks" / date / f"{r['image_id']}.png"
            stats[ensure_link(mask_link, (PROJ / g["mask_path"]).resolve())] += 1
        row = dict(r)
        row["link_image"] = str(crop_link.relative_to(IG))
        row["link_mask"] = str(mask_link.relative_to(IG)) if mask_link else ""
        new_index.append(row)
        per_ear[ear].append(row)

    # 4) 重建根 index
    write_csv(IDX, new_index, FIELDS)

    # 5) 每 Ear ID manifest（含无合格样本者，仅表头）
    ears = sorted({r["ear_id"] for r in rows(DATA / "identity/identity_observations.csv")}
                  | set(per_ear))
    for ear in ears:
        ear_dir = IG / ear
        ear_dir.mkdir(parents=True, exist_ok=True)
        write_csv(ear_dir / "manifest.csv", per_ear.get(ear, []), FIELDS)

    # 6) 剔除索引
    exc_rows = []
    for g in sorted(excluded, key=lambda x: (x["ear_id"], x["date_label"], x["image_id"])):
        reason = {"discard": "人工判定丢弃", "interference": "遮挡/干扰隔离"}.get(
            g["review_decision"], g["review_decision"])
        exc_rows.append({
            "image_id": g["image_id"], "ear_id": g["ear_id"],
            "observation_id": g["observation_id"], "date_label": g["date_label"],
            "video_date": g["video_date"], "review_decision": g["review_decision"],
            "review_status": g["review_status"], "visual_grade": g["visual_grade"],
            "exclusion_reason": reason, "source_crop_path": g["crop_path"],
            "source_mask_path": g["mask_path"], "crop_sha256": g["crop_sha256"],
            "source_stage3_folder": g["source_stage3_folder"],
        })
    write_csv(IG / "index_excluded.csv", exc_rows, EXC_FIELDS)

    print(f"备份 index: {backup.relative_to(PROJ)}")
    print(f"软链: {dict(stats)}")
    print(f"身份目录={len(ears)} 索引={len(new_index)} 剔除索引={len(exc_rows)}")
    print(f"A={sum(1 for r in new_index if r['grade']=='A')} "
          f"B={sum(1 for r in new_index if r['grade']!='A')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
