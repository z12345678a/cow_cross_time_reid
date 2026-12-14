#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""构建 09_reid_baseline 的 Track-disjoint 数据集清单（只读原始图库）。

输出目录：outputs/09_reid_baseline/
    dataset_manifest.csv   全部样本及 split 归属
    train_manifest.csv     训练集
    val_manifest.csv       验证集
    split_summary.csv      每个 Ear ID 的统计与可评估性
    split_check.md         划分检查报告

划分原则：
- 以 Track ID 为分组单位，同一 Track 只能进入 train 或 val。
- 每个身份至少需要 1 个训练 Track（且至少 2 个干净训练样本）和 1 个独立验证 Track。
- 不满足条件的身份标记为 unavailable，不强行拆分。
- 训练样本排除：非完整样本、背景污染 high、Mask 组件数 >= 4。
- 验证样本保留该 Track 上全部完整样本，用于真实反映泛化表现。
"""

from __future__ import annotations

import csv
import random
from collections import defaultdict
from datetime import datetime
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
GALLERY = PROJECT / "data/cow_visual_gallery/9_25_expanded"
QUALITY = PROJECT / "reports/gallery_quality/9_25_expanded/gallery_quality_summary.csv"
OUT = PROJECT / "outputs/09_reid_baseline"

SEED = 42
VAL_RATIO = 0.25
MAX_BG = "high"
MAX_MASK_COMPONENTS = 3


def read_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def clean_for_train(row: dict) -> tuple[bool, str]:
    if row.get("complete_sample") != "true":
        return False, "incomplete_sample"
    if row.get("background_contamination_status") == MAX_BG:
        return False, "high_background_contamination"
    try:
        n = int(row.get("mask_components") or 0)
    except ValueError:
        n = 0
    if n > MAX_MASK_COMPONENTS:
        return False, f"mask_components={n}"
    return True, ""


def build_dataset() -> dict:
    rows = read_csv(QUALITY)
    by_ear = defaultdict(list)
    for r in rows:
        by_ear[r["ear_id"]].append(r)

    ear_order = sorted(by_ear)
    labels = {}
    splits = {}
    reasons = {}
    summary = []

    for ear in ear_order:
        items = by_ear[ear]
        tracks = sorted({r["track_id"] for r in items})
        complete_tracks = sorted({r["track_id"] for r in items if r["complete_sample"] == "true"})
        n_tracks = len(tracks)

        ineligible = ""
        if n_tracks < 2:
            ineligible = "仅有 1 个独立 Track，无法形成 Track-disjoint 划分"
        else:
            n_val = max(1, int(len(complete_tracks) * VAL_RATIO + 0.5))
            n_val = min(n_val, len(complete_tracks) - 1)
            rng = random.Random(f"{SEED}:{ear}")
            chosen = None
            # 搜索满足“训练集至少 2 个干净样本、至少 1 个训练 Track”的验证 Track 组合
            for _ in range(500):
                pick = set(rng.sample(complete_tracks, n_val))
                train_items = [r for r in items
                               if r["track_id"] not in pick and clean_for_train(r)[0]]
                train_tracks = {r["track_id"] for r in train_items}
                if len(train_items) >= 2 and len(train_tracks) >= 1:
                    chosen = pick
                    break
            if chosen is None:
                ineligible = "质量过滤后训练 Track 或训练样本不足"
            else:
                for r in items:
                    if r["track_id"] in chosen:
                        splits[r["sample_id"]] = ("val", "")
                    else:
                        ok, why = clean_for_train(r)
                        splits[r["sample_id"]] = ("train", "") if ok else ("excluded", why)

        if ineligible:
            for r in items:
                splits[r["sample_id"]] = ("unavailable", ineligible)

        n_train = sum(1 for r in items if splits[r["sample_id"]][0] == "train")
        n_val = sum(1 for r in items if splits[r["sample_id"]][0] == "val")
        train_tracks = {r["track_id"] for r in items if splits[r["sample_id"]][0] == "train"}
        val_tracks = {r["track_id"] for r in items if splits[r["sample_id"]][0] == "val"}
        if ineligible:
            reasons[ear] = ineligible
        elif n_train < 2 or n_val < 1:
            reasons[ear] = "训练或验证样本不足"
        else:
            labels[ear] = len(labels)
            reasons[ear] = ""

        summary.append({
            "ear_id": ear,
            "total_samples": len(items),
            "high_quality_samples": sum(1 for r in items if r["high_quality"] == "true"),
            "unique_tracks": n_tracks,
            "train_tracks": len(train_tracks),
            "val_tracks": len(val_tracks),
            "train_samples": n_train,
            "val_samples": n_val,
            "eligible": str(not ineligible and n_train >= 2 and n_val >= 1).lower(),
            "reason": reasons[ear],
        })

    return {"rows": rows, "splits": splits, "labels": labels, "summary": summary}


def sample_row(r: dict, split: str, exclusion: str, label: int | None) -> dict:
    sid = r["sample_id"]
    masked = GALLERY / r["ear_id"] / "masked_crops" / f"{sid}.png"
    original = GALLERY / r["ear_id"] / "original_crops" / f"{sid}.jpg"
    mask = GALLERY / r["ear_id"] / "masks" / f"{sid}.png"
    image = masked if masked.is_file() else original
    return {
        "sample_id": sid,
        "ear_id": r["ear_id"],
        "track_id": r["track_id"],
        "frame_idx": r["frame_idx"],
        "instance_id": r["instance_id"],
        "split": split,
        "label": "" if label is None else label,
        "image_path": str(image),
        "mask_path": str(mask) if mask.is_file() else "",
        "original_path": str(original) if original.is_file() else "",
        "complete_sample": r["complete_sample"],
        "high_quality": r["high_quality"],
        "quality_status": r["quality_status"],
        "background_contamination": r["background_contamination_status"],
        "mask_components": r["mask_components"],
        "binding_status": r["binding_status"],
        "exclusion_reason": exclusion,
    }


def write_outputs(ds: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    splits, labels, rows = ds["splits"], ds["labels"], ds["rows"]

    manifest = [sample_row(r, splits[r["sample_id"]][0], splits[r["sample_id"]][1],
                           labels.get(r["ear_id"])) for r in rows]
    fields = ["sample_id", "ear_id", "track_id", "frame_idx", "instance_id", "split", "label",
              "image_path", "mask_path", "original_path", "complete_sample", "high_quality",
              "quality_status", "background_contamination", "mask_components", "binding_status",
              "exclusion_reason"]
    write_csv(OUT / "dataset_manifest.csv", manifest, fields)
    write_csv(OUT / "train_manifest.csv", [m for m in manifest if m["split"] == "train"], fields)
    write_csv(OUT / "val_manifest.csv", [m for m in manifest if m["split"] == "val"], fields)
    write_csv(OUT / "split_summary.csv", ds["summary"],
              ["ear_id", "total_samples", "high_quality_samples", "unique_tracks",
               "train_tracks", "val_tracks", "train_samples", "val_samples", "eligible", "reason"])

    lines = [
        "# 09_reid_baseline 数据集划分检查",
        "",
        f"生成时间：{datetime.now().astimezone().isoformat(timespec='seconds')}",
        "",
        "## 划分规则",
        "",
        "- 以 Track ID 为分组单位，同一 Track 不同时进入训练集和验证集。",
        "- 每个身份至少 1 个训练 Track（且 ≥2 个干净训练样本）+ 1 个独立验证 Track。",
        "- 训练集排除：非完整样本、背景污染 high、Mask 组件数 ≥ 4。",
        "- 验证集保留验证 Track 上全部完整样本，不按质量挑选。",
        f"- 随机种子 {SEED}，验证 Track 比例约 {VAL_RATIO:.0%}（至少 1 个）。",
        "",
        "## 每个 Ear ID 统计",
        "",
        "| Ear ID | 总样本 | 高质量 | Track 数 | 训练 Track | 验证 Track | 训练样本 | 验证样本 | 可独立评估 | 说明 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for s in ds["summary"]:
        lines.append(
            f"| {s['ear_id']} | {s['total_samples']} | {s['high_quality_samples']} | {s['unique_tracks']} | "
            f"{s['train_tracks']} | {s['val_tracks']} | {s['train_samples']} | {s['val_samples']} | "
            f"{s['eligible']} | {s['reason']} |")

    eligible = [s["ear_id"] for s in ds["summary"] if s["eligible"] == "true"]
    unavailable = [s["ear_id"] for s in ds["summary"] if s["eligible"] != "true"]
    train_n = sum(s["train_samples"] for s in ds["summary"])
    val_n = sum(s["val_samples"] for s in ds["summary"])
    train_tracks = sum(s["train_tracks"] for s in ds["summary"])
    val_tracks = sum(s["val_tracks"] for s in ds["summary"])
    lines += [
        "",
        "## 检查结论",
        "",
        f"- 可训练身份（{len(eligible)}）：{', '.join(eligible)}",
        f"- 无法独立评估身份（{len(unavailable)}）：{', '.join(unavailable)}",
        f"- 训练样本 {train_n}，训练 Track {train_tracks}；验证样本 {val_n}，验证 Track {val_tracks}。",
        "- 0827 与 0795 均作为独立身份参与划分，未合并。",
        "- 划分通过后直接进入第一轮训练，不新增全量人工审核。",
        "",
        "## 无独立评估能力的身份说明",
        "",
    ]
    for s in ds["summary"]:
        if s["eligible"] != "true":
            lines.append(f"- {s['ear_id']}：{s['reason']}（总样本 {s['total_samples']}，Track {s['unique_tracks']}）。")
    (OUT / "split_check.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main() -> int:
    ds = build_dataset()
    write_outputs(ds)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
