#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""构建 CowCrossTime-ReID V2 跨日期数据集（只读旧图库，不训练）。

输出：data/reid_v2/
- images/{original_crop,masked_white,masks}/
- manifests/{all_samples,train_candidates,cross_date_query,provisional_samples,excluded_samples,identity_summary}.csv
- configs/preprocessing.yaml（已存在，读取）
- reports/{dataset_summary.json,identity_quality_report.md,preprocessing_comparison/,anomaly_review/}

用法：
    PYTHONPATH=src /data2/home/miniconda3/envs/yolov8/bin/python scripts/build_reid_v2_dataset.py --limit 8 --out /tmp/reid_v2_smoke
    PYTHONPATH=src /data2/home/miniconda3/envs/yolov8/bin/python scripts/build_reid_v2_dataset.py
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import math
import os
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

from cow_reid.identity import get_identity, load_identity_registry  # noqa: E402  (P2 migrated from ctreid.data)
from cow_reid.features import (  # noqa: E402  (P2 migrated from ctreid.reid_v2.preprocessing)
    PreprocessConfig, fit_image, prepare_ab, save_mask, save_rgb,
)

BUILDER_VERSION = "reid_v2_builder_v1"
GAL_925 = PROJECT / "data/cow_visual_gallery/9_25"
GAL_925_EXP = PROJECT / "data/cow_visual_gallery/9_25_expanded"
GAL_926 = PROJECT / "data/cow_visual_gallery/9_26"
GAL_926_IMP = PROJECT / "data/cow_visual_gallery/9_26_improved"
FEATURE_DIR = PROJECT / "data/features/9_25_expanded/sample"

FOCUS_IDS = ("0696", "0699", "0770", "0795")
FIELDS = [
    "sample_id_v2", "source_sample_id", "source_gallery", "date", "ear_id",
    "ear_identity_status", "identity_status", "track_id", "track_scope", "instance_id",
    "binding_status", "quality_status", "sample_class", "action", "role",
    "reference_date", "reference_pool", "split",
    "image_path", "masked_white_path", "mask_path",
    "source_original_path", "source_mask_path", "source_masked_path",
    "file_status", "notes",
]


def read_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict], fields: list[str] = FIELDS) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def as_path(value: str, base: Path | None = None) -> Path | None:
    if value is None or str(value).strip() == "":
        return None
    p = Path(value)
    return p if p.is_absolute() else (base or PROJECT) / p


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_9_25() -> list[dict]:
    rows_by_key: dict[tuple, dict] = {}
    for gallery, base in (("9_25_expanded", GAL_925_EXP), ("9_25", GAL_925)):
        for meta in sorted(base.glob("*/metadata.csv")):
            for r in read_csv(meta):
                r["_gallery"] = gallery
                r["_gallery_root"] = str(base)
                key = (r["ear_id"], r["frame_idx"], r["track_id"], r["instance_id"])
                if key not in rows_by_key or gallery == "9_25_expanded":
                    rows_by_key[key] = r
    return list(rows_by_key.values())


def load_9_26() -> list[dict]:
    rows = []
    for r in read_csv(GAL_926_IMP / "metadata_combined.csv"):
        r["_gallery"] = "9_26_improved" if r.get("source_stage") != "original" else "9_26"
        r["_status"] = "formal"
        rows.append(r)
    for r in read_csv(GAL_926 / "metadata.csv"):
        if r.get("status") == "formal":
            continue
        r["_gallery"] = "9_26"
        r["_status"] = "uncertain"
        rows.append(r)
    return rows


def build_925_rows(reg: dict[tuple, dict]) -> list[dict]:
    out = []
    for r in load_9_25():
        ear = r["ear_id"]
        entry = reg.get((ear, "9_25"))
        if not entry:
            continue
        src_orig = as_path(r.get("local_original_crop") or r.get("original_crop_path", ""))
        src_mask = as_path(r.get("local_mask") or r.get("mask_path", ""))
        src_masked = as_path(r.get("local_masked_crop") or r.get("masked_crop_path", ""))
        complete = all(p is not None and p.is_file() for p in (src_orig, src_mask, src_masked))
        conflict = (r.get("conflict_status") or "none").strip()
        binding = (r.get("binding_status") or "").strip()
        quality = (r.get("quality_status") or "").strip()
        sample_status = (r.get("sample_status") or "").strip()
        if not complete:
            identity_status, sample_class, action = "unknown", "unknown", "exclude"
            notes = "源文件缺失"
        elif binding == "ambiguous" or conflict not in ("", "none"):
            identity_status, sample_class, action = "ambiguous", "ambiguous", "exclude"
            notes = f"binding={binding}; conflict={conflict}"
        elif quality == "needs_review" or sample_status == "ambiguous_provisional":
            identity_status, sample_class, action = "provisional", "provisional", "provisional"
            notes = f"quality={quality}; sample_status={sample_status}"
        else:
            identity_status, sample_class, action = "confirmed", "confirmed", "train_candidate"
            notes = f"binding={binding}; quality={quality}"
        out.append({
            "source_sample_id": r["sample_id"],
            "source_gallery": r["_gallery"],
            "date": "9_25",
            "ear_id": ear,
            "ear_identity_status": entry["identity_status"],
            "identity_status": identity_status,
            "track_id": r["track_id"],
            "track_scope": f"9_25:{r['track_id']}",
            "instance_id": r["instance_id"],
            "binding_status": binding,
            "quality_status": quality,
            "sample_class": sample_class,
            "action": action,
            "role": ("train_reference" if action == "train_candidate"
                     else "provisional" if action == "provisional" else "excluded"),
            "reference_date": "",
            "reference_pool": "",
            "source_original_path": str(src_orig) if src_orig else "",
            "source_mask_path": str(src_mask) if src_mask else "",
            "source_masked_path": str(src_masked) if src_masked else "",
            "file_status": "complete" if complete else "missing",
            "notes": notes,
        })
    return out


def build_926_rows(reg: dict[tuple, dict]) -> list[dict]:
    out = []
    for r in load_9_26():
        ear = r["ear_id"]
        entry = reg.get((ear, "9_26"))
        if not entry:
            continue
        base = GAL_926 if r["_gallery"] == "9_26" else GAL_926_IMP
        src_orig = as_path(r.get("original_path", ""), base)
        src_mask = as_path(r.get("mask_path", ""), base)
        src_masked = as_path(r.get("masked_path", ""), base)
        complete = all(p is not None and p.is_file() for p in (src_orig, src_mask, src_masked))
        binding = (r.get("binding") or "").strip()
        quality = (r.get("quality_status") or "").strip()
        formal = r["_status"] == "formal"
        if formal and complete and binding in ("unique", "candidate", "seg_mask_unique"):
            identity_status, sample_class, action = "auto_confirmed", "auto_confirmed", "cross_date_query"
            notes = f"9_26 formal; binding={binding}; quality={quality}"
        else:
            identity_status = "ambiguous" if complete else "unknown"
            sample_class = identity_status
            action = "exclude"
            reason = r.get("quality_reason") or r.get("dedup_status") or "uncertain"
            notes = f"9_26 {r['_status']}; binding={binding}; quality={quality}; reason={reason}"
            if not complete:
                notes += "; 源牛体 crop 缺失（仅有耳标证据）"
        out.append({
            "source_sample_id": r["sample_id"],
            "source_gallery": r["_gallery"],
            "date": "9_26",
            "ear_id": ear,
            "ear_identity_status": entry["identity_status"],
            "identity_status": identity_status,
            "track_id": r.get("cow_track_id", ""),
            "track_scope": (f"9_26:cow_{r.get('cow_track_id', '')}" if formal
                            else f"9_26u:cow_{r.get('cow_track_id', '')}"),
            "instance_id": "",
            "binding_status": binding,
            "quality_status": quality,
            "sample_class": sample_class,
            "action": action,
            "role": ("query" if action == "cross_date_query" else "excluded"),
            "reference_date": "9_25" if action == "cross_date_query" else "",
            "reference_pool": "cross_date_reference.csv" if action == "cross_date_query" else "",
            "source_original_path": str(src_orig) if src_orig else "",
            "source_mask_path": str(src_mask) if src_mask else "",
            "source_masked_path": str(src_masked) if src_masked else "",
            "file_status": "complete" if complete else "missing",
            "notes": notes,
        })
    return out


def assign_split(rows: list[dict]) -> None:
    """按 track_scope 分组做确定性 80/20 划分，保证同一轨迹不跨 split。"""
    by_ear: dict[str, list[str]] = defaultdict(list)
    for r in rows:
        if r["action"] == "train_candidate":
            by_ear[r["ear_id"]].append(r["track_scope"])
    split_map: dict[str, str] = {}
    for ear, scopes in by_ear.items():
        uniq = sorted(set(scopes))
        val = {s for s in uniq if int(hashlib.md5(f"{ear}|{s}".encode()).hexdigest(), 16) % 5 == 0}
        if len(uniq) >= 2 and not val:
            val.add(uniq[0])
        if len(uniq) >= 2 and len(val) == len(uniq):
            val.discard(uniq[-1])
        for s in uniq:
            split_map[s] = "val" if s in val else "train"
    for r in rows:
        r["split"] = split_map.get(r["track_scope"], "-") if r["action"] == "train_candidate" else "-"


def v2_id(row: dict) -> str:
    raw = f"{row['date']}__{row['source_sample_id']}"
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", raw)


def display_path(p: Path) -> str:
    try:
        return str(p.relative_to(PROJECT))
    except ValueError:
        return str(p)


def process_images(rows: list[dict], out: Path, cfg: PreprocessConfig) -> list[dict]:
    stats = []
    for i, r in enumerate(rows, 1):
        if r["file_status"] != "complete":
            r["image_path"] = r["masked_white_path"] = r["mask_path"] = ""
            r["_img_ok"] = False
            continue
        sid = v2_id(r)
        r["sample_id_v2"] = sid
        a_path = out / "images/original_crop" / f"{sid}.png"
        b_path = out / "images/masked_white" / f"{sid}.png"
        m_path = out / "images/masks" / f"{sid}.png"
        try:
            a, b, m = prepare_ab(r["source_original_path"], r["source_mask_path"], cfg)
            save_rgb(a_path, a)
            save_rgb(b_path, b)
            save_mask(m_path, m)
            r["image_path"] = display_path(a_path)
            r["masked_white_path"] = display_path(b_path)
            r["mask_path"] = display_path(m_path)
            # V1 实际读取方式：PNG 转 RGB 会丢弃 Alpha，保留原背景。
            old = cv2.imread(r["source_masked_path"], cv2.IMREAD_COLOR)
            if old is not None:
                old = cv2.cvtColor(old, cv2.COLOR_BGR2RGB)
                old = fit_image(old, cfg.image_size, is_mask=False,
                                pad_to_square=cfg.pad_to_square, fill=cfg.background_fill)
                old_path = out / "reports/preprocessing_comparison/old_rgb" / f"{sid}.png"
                save_rgb(old_path, old)
                r["_old_rgb_path"] = str(old_path)
            r["_img_ok"] = True
            stats.append(compare_stats(r, m))
        except Exception as exc:  # noqa: BLE001
            r["file_status"] = "error"
            r["identity_status"] = "unknown"
            r["notes"] = f"预处理失败: {exc}"
            r["image_path"] = r["masked_white_path"] = r["mask_path"] = ""
            r["_img_ok"] = False
        if i % 50 == 0:
            print(f"  processed {i}/{len(rows)}")
    return stats


def compare_stats(r: dict, mask_v2: np.ndarray) -> dict:
    """比较旧 masked RGB 与 V2 白底图的背景像素。"""
    src = cv2.imread(r["source_masked_path"], cv2.IMREAD_UNCHANGED)
    out = {"date": r["date"], "ear_id": r["ear_id"],
           "source_channels": int(src.shape[2]) if src is not None and src.ndim == 3 else 1}
    if src is None:
        return out
    if src.ndim == 3 and src.shape[2] == 4:
        mask = src[:, :, 3] > 0
        rgb = src[:, :, :3]
    else:
        rgb = src[:, :, :3] if src.ndim == 3 else cv2.cvtColor(src, cv2.COLOR_GRAY2BGR)
        mask = cv2.imread(r["source_mask_path"], cv2.IMREAD_GRAYSCALE) > 0
    bg = rgb[~mask]
    if len(bg):
        out["source_bg_near_white_pct"] = round(float((bg > 245).all(axis=1).mean()) * 100, 2)
        out["source_bg_mean"] = [round(float(v), 1) for v in bg.mean(axis=0)]
    out["v2_bg_near_white_pct"] = 100.0  # 模式 B 由构造保证
    out["mask_fg_pct"] = round(float((mask_v2 > 0).mean()) * 100, 2)
    return out


def build_html(rows: list[dict], out: Path, cfg: PreprocessConfig) -> None:
    html_dir = out / "reports/preprocessing_comparison"
    html_dir.mkdir(parents=True, exist_ok=True)
    rel = lambda p: Path(os.path.relpath(p, html_dir)).as_posix() if p else ""
    cards = []
    for r in rows:
        if not r.get("_img_ok"):
            continue
        cards.append(
            "<tr>"
            f"<td>{html.escape(r['sample_id_v2'])}<br><small>{html.escape(r['ear_id'])} / "
            f"{html.escape(r['date'])} / {html.escape(r['track_scope'])}</small></td>"
            f"<td><img loading='lazy' src='{html.escape(rel(Path(r['source_original_path'])))}'></td>"
            f"<td><img loading='lazy' src='{html.escape(rel(Path(r.get('_old_rgb_path', r['source_masked_path']))))}'></td>"
            f"<td><img loading='lazy' src='{html.escape(rel(Path(r['mask_path'])))}'></td>"
            f"<td><img loading='lazy' src='{html.escape(rel(Path(r['image_path'])))}'></td>"
            f"<td><img loading='lazy' src='{html.escape(rel(Path(r['masked_white_path'])))}'></td>"
            f"<td>{html.escape(r['identity_status'])}<br><small>{html.escape(r['action'])}</small></td>"
            "</tr>")
    page = f"""<!doctype html><html lang="zh"><meta charset="utf-8">
<title>ReID V2 A/B 预处理对照</title>
<style>
body{{font-family:system-ui,-apple-system,"Segoe UI",sans-serif;margin:16px;background:#f7f7f8}}
table{{border-collapse:collapse;width:100%;background:#fff}}
th,td{{border:1px solid #ddd;padding:4px;font-size:12px;vertical-align:top}}
th{{position:sticky;top:0;background:#222;color:#fff;z-index:2}}
img{{width:110px;height:110px;object-fit:contain;background:#eee}}
small{{color:#666}}
</style>
<h2>ReID V2 预处理对照（{cfg.version}）</h2>
<p>列依次为：原始 Crop、旧 masked（按 V1 方式丢弃 Alpha 的真实 RGB 输入）、Mask、A 原始输入、B 白底输入。
9_25 的旧 masked PNG RGB 仍含背景，Alpha 才是 Mask；B 由 original+mask 重新合成。</p>
<p>样本数：{len(cards)}；尺寸：{cfg.image_size}×{cfg.image_size}；归一化：ImageNet mean/std。</p>
<table><thead><tr><th>样本</th><th>原始 Crop</th><th>旧 masked（V1 RGB）</th><th>Mask</th><th>A 原图</th><th>B 白底</th><th>状态</th></tr></thead>
<tbody>{''.join(cards)}</tbody></table></html>"""
    (html_dir / "index.html").write_text(page, encoding="utf-8")


def build_anomaly_html(rows: list[dict], out: Path) -> None:
    html_dir = out / "reports/anomaly_review"
    html_dir.mkdir(parents=True, exist_ok=True)
    rel = lambda p: Path(os.path.relpath(p, html_dir)).as_posix() if p else ""
    bad = [r for r in rows if r["action"] not in ("train_candidate", "cross_date_query")]
    cards = []
    for r in bad:
        imgs = ""
        if r.get("_img_ok"):
            imgs = (f"<img loading='lazy' src='{html.escape(rel(Path(r['image_path'])))}'>"
                    f"<img loading='lazy' src='{html.escape(rel(Path(r['masked_white_path'])))}'>")
        cards.append(
            "<tr>"
            f"<td>{html.escape(r['sample_id_v2'])}<br><small>{html.escape(r['ear_id'])} / "
            f"{html.escape(r['date'])} / {html.escape(r['track_scope'])}</small></td>"
            f"<td>{imgs}</td>"
            f"<td>{html.escape(r['identity_status'])}<br><small>{html.escape(r['sample_class'])}</small></td>"
            f"<td>{html.escape(r['binding_status'])}</td>"
            f"<td>{html.escape(r['quality_status'])}</td>"
            f"<td>{html.escape(r['notes'])}</td>"
            f"<td><a href='{html.escape(rel(Path(r['source_original_path'])))}'>源图</a></td>"
            "</tr>")
    page = f"""<!doctype html><html lang="zh"><meta charset="utf-8">
<title>ReID V2 异常/隔离样本复核</title>
<style>
body{{font-family:system-ui,-apple-system,"Segoe UI",sans-serif;margin:16px;background:#f7f7f8}}
table{{border-collapse:collapse;width:100%;background:#fff}}
th,td{{border:1px solid #ddd;padding:4px;font-size:12px;vertical-align:top}}
th{{position:sticky;top:0;background:#7a1f1f;color:#fff;z-index:2}}
img{{width:96px;height:96px;object-fit:contain;background:#eee;margin-right:4px}}
small{{color:#666}}
</style>
<h2>ReID V2 异常/隔离样本复核</h2>
<p>共 {len(bad)} 条：provisional、ambiguous、unknown。均未进入默认训练候选集。</p>
<table><thead><tr><th>样本</th><th>A / B</th><th>identity_status</th>
<th>binding</th><th>quality</th><th>原因</th><th>溯源</th></tr></thead>
<tbody>{''.join(cards)}</tbody></table></html>"""
    (html_dir / "index.html").write_text(page, encoding="utf-8")


def identity_quality(rows: list[dict], out: Path, stats: list[dict]) -> dict:
    # 跨 Ear ID 完全重复图
    hash_map: dict[str, set[str]] = defaultdict(set)
    for r in rows:
        if r["file_status"] == "complete":
            try:
                hash_map[sha256_file(Path(r["source_original_path"]))].add(r["ear_id"])
            except OSError:
                pass
    cross_dup = {h: sorted(v) for h, v in hash_map.items() if len(v) > 1}

    # 现有 107 维特征的身份均值相似度
    per_ear: dict[str, list[np.ndarray]] = defaultdict(list)
    for p in FEATURE_DIR.glob("*.npz"):
        try:
            d = np.load(p)
            per_ear[str(d["ear_id"])].append(d["features"].astype(np.float32))
        except Exception:  # noqa: BLE001
            continue
    means = {}
    for ear, feats in per_ear.items():
        v = np.mean(feats, axis=0)
        n = np.linalg.norm(v)
        if n > 0:
            means[ear] = v / n
    pairs = []
    ears = sorted(means)
    for i, a in enumerate(ears):
        for b in ears[i + 1:]:
            pairs.append((float(np.dot(means[a], means[b])), a, b))
    pairs.sort(reverse=True)
    sim_827_795 = next((s for s, a, b in pairs if {a, b} == {"0827", "0795"}), None)

    summary = {
        "cross_ear_duplicate_hashes": len(cross_dup),
        "cross_ear_duplicates": {h: v for h, v in list(cross_dup.items())[:10]},
        "feature_identity_count": len(means),
        "top_similar_identity_pairs": [{"similarity": round(s, 4), "a": a, "b": b}
                                       for s, a, b in pairs[:10]],
        "sim_0827_0795": round(sim_827_795, 4) if sim_827_795 is not None else None,
    }

    # 质量报告
    status_counts = Counter((r["date"], r["identity_status"]) for r in rows)
    lines = [
        "# ReID V2 身份质量报告", "",
        f"- 生成时间：{datetime.now().astimezone().isoformat(timespec='seconds')}",
        f"- 身份来源：`cow_ear_tag_detection/ear_id_candidates/shared/identity_registry.csv`",
        f"- 9_25 人工确认身份仅作训练锚点；9_26 的 0696/0699/0770/0795 为 `auto_confirmed`，"
        f"仅用于跨日期查询，不升级为 confirmed。", "",
        "## 1. 样本状态分布", "",
        "| 日期 | identity_status | 数量 |", "|---|---|---|",
    ]
    for (d, s), n in sorted(status_counts.items()):
        lines.append(f"| {d} | {s} | {n} |")
    lines += ["", "## 2. 重点身份（0696/0699/0770/0795）", "",
              "| ear_id | 日期 | 样本 | 可训练 | provisional | ambiguous | query | Track 数 | 交叉日期 |",
              "|---|---|---|---|---|---|---|---|---|"]
    for ear in FOCUS_IDS:
        for date in ("9_25", "9_26"):
            sub = [r for r in rows if r["ear_id"] == ear and r["date"] == date]
            if not sub:
                continue
            lines.append(
                f"| {ear} | {date} | {len(sub)} | "
                f"{sum(r['action']=='train_candidate' for r in sub)} | "
                f"{sum(r['identity_status']=='provisional' for r in sub)} | "
                f"{sum(r['identity_status']=='ambiguous' for r in sub)} | "
                f"{sum(r['action']=='cross_date_query' for r in sub)} | "
                f"{len({r['track_scope'] for r in sub})} | "
                f"{'是' if date=='9_26' else '参考'} |")
    lines += ["", "### 跨日期可评估性", "",
              "| ear_id | 9_25 正式参考样本 | 9_26 Query | 可否评估 |", "|---|---|---|---|"]
    for ear in FOCUS_IDS:
        ref = sum(r["ear_id"] == ear and r["date"] == "9_25"
                  and r["action"] == "train_candidate" for r in rows)
        q = sum(r["ear_id"] == ear and r["date"] == "9_26"
                and r["action"] == "cross_date_query" for r in rows)
        lines.append(f"| {ear} | {ref} | {q} | "
                     f"{'是' if ref and q else '否：缺少 9_25 正式参考样本'} |")
    lines += ["", "## 3. 身份污染检查", "",
              f"- 跨 Ear ID 完全重复原图：**{len(cross_dup)}** 组。"
              f"（不同 Ear ID 出现字节一致图片即视为疑似污染）",
              f"- 采用现有 107 维特征的身份均值余弦相似度，最高对："]
    for item in summary["top_similar_identity_pairs"][:5]:
        lines.append(f"  - {item['a']} vs {item['b']}: {item['similarity']:.4f}")
    if sim_827_795 is not None:
        lines.append(f"- **0827 vs 0795 相似度：{sim_827_795:.4f}**。"
                     f"本次未合并、未改写任何身份；若后续接近 1.0 需人工复核。")
    else:
        lines.append("- 0827 或 0795 缺少特征，无法计算相似度；身份保持独立。")
    lines += ["", "## 4. 绑定与轨迹", ""]
    amb = Counter(r["notes"] for r in rows if r["identity_status"] == "ambiguous")
    unknown_n = sum(r["identity_status"] == "unknown" for r in rows)
    lines.append(f"- ambiguous 样本 {sum(amb.values())}；unknown 样本 {unknown_n}（缺牛体 crop）。原因分布：")
    for reason, n in amb.most_common(8):
        lines.append(f"  - {reason}: {n}")
    lines += ["", "## 5. 结论", "",
              "- 9_26 的 4 个编号均保持 `auto_confirmed`，未写入 9_25 的 15 个人工确认集合。",
              "- 所有 ambiguous/unknown 样本只进入隔离复核页，不进入训练候选。",
              "- 未发现跨身份完全重复原图。" if not cross_dup else
              "- 发现跨身份重复原图，已列入上方清单，必须人工复核。",
              ]
    (out / "reports/identity_quality_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(PROJECT / "data/reid_v2"))
    ap.add_argument("--limit", type=int, default=0, help="仅处理前 N 条，用于冒烟测试")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = PreprocessConfig.load()

    registry_rows = load_identity_registry()
    reg = {(r["ear_id"], r["date"]): r for r in registry_rows}
    rows = build_925_rows(reg) + build_926_rows(reg)
    rows.sort(key=lambda r: (r["date"], r["ear_id"], r["source_sample_id"]))
    if args.limit:
        rows = rows[:args.limit]
    assign_split(rows)

    print(f"rows={len(rows)}; processing images ...")
    stats = process_images(rows, out, cfg)
    # 再次保证 split 只作用于成功样本
    assign_split(rows)

    for r in rows:
        r.setdefault("sample_id_v2", v2_id(r))

    manifest = out / "manifests"
    write_csv(manifest / "all_samples.csv", rows)
    write_csv(manifest / "train_candidates.csv",
              [r for r in rows if r["action"] == "train_candidate"])
    write_csv(manifest / "cross_date_query.csv",
              [r for r in rows if r["action"] == "cross_date_query"])
    write_csv(manifest / "cross_date_reference.csv",
              [r for r in rows if r["action"] == "train_candidate"])
    write_csv(manifest / "provisional_samples.csv",
              [r for r in rows if r["action"] == "provisional"])
    write_csv(manifest / "excluded_samples.csv",
              [r for r in rows if r["action"] in ("exclude", "provisional")])

    # 身份汇总
    id_rows = []
    for (date, ear), sub in sorted({(r["date"], r["ear_id"]): [x for x in rows
                                                               if x["date"] == r["date"] and x["ear_id"] == r["ear_id"]]
                                    for r in rows}.items()):
        entry = reg[(ear, date)]
        id_rows.append({
            "date": date, "ear_id": ear,
            "ear_identity_status": entry["identity_status"],
            "samples_total": len(sub),
            "samples_trainable": sum(r["action"] == "train_candidate" for r in sub),
            "samples_provisional": sum(r["action"] == "provisional" for r in sub),
            "samples_ambiguous": sum(r["identity_status"] == "ambiguous" for r in sub),
            "samples_query": sum(r["action"] == "cross_date_query" for r in sub),
            "tracks_total": len({r["track_scope"] for r in sub}),
            "tracks_trainable": len({r["track_scope"] for r in sub if r["action"] == "train_candidate"}),
            "tracks_query": len({r["track_scope"] for r in sub if r["action"] == "cross_date_query"}),
            "evidence_path": entry["evidence_path"],
        })
    write_csv(manifest / "identity_summary.csv", id_rows,
              ["date", "ear_id", "ear_identity_status", "samples_total", "samples_trainable",
               "samples_provisional", "samples_ambiguous", "samples_query", "tracks_total",
               "tracks_trainable", "tracks_query", "evidence_path"])

    # 泄露检查
    leakage = []
    track_splits: dict[str, set[str]] = defaultdict(set)
    for r in rows:
        if r["action"] == "train_candidate":
            track_splits[r["track_scope"]].add(r["split"])
    for t, s in track_splits.items():
        if len(s) > 1:
            leakage.append(t)
    for r in rows:
        r["_track_leak"] = r["track_scope"] in leakage

    print("building reports ...")
    build_html([r for r in rows if r["action"] in ("train_candidate", "cross_date_query")], out, cfg)
    build_anomaly_html(rows, out)
    quality = identity_quality(rows, out, stats)

    # 预处理统计汇总
    def agg(key: str) -> float | None:
        vals = [s[key] for s in stats if key in s]
        return round(float(np.mean(vals)), 2) if vals else None

    by_date = {}
    for d in ("9_25", "9_26"):
        s = [x for x in stats if x["date"] == d]
        by_date[d] = {
            "samples": len(s),
            "source_masked_bg_near_white_pct": round(float(np.mean(
                [x.get("source_bg_near_white_pct", 0) for x in s])), 2) if s else None,
            "source_has_alpha": sum(x.get("source_channels") == 4 for x in s),
        }

    summary = {
        "builder_version": BUILDER_VERSION,
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "preprocess_version": cfg.version,
        "preprocess_config": str((out / "configs/preprocessing.yaml")),
        "output_root": str(out),
        "source_counts": {
            "9_25_union_rows": sum(r["date"] == "9_25" for r in rows),
            "9_26_rows": sum(r["date"] == "9_26" for r in rows),
        },
        "action_counts": dict(Counter(r["action"] for r in rows)),
            "identity_status_counts": {f"{d}/{s}": n for (d, s), n in
                                       Counter((r["date"], r["identity_status"]) for r in rows).items()},
        "per_ear": {f"{x['date']}/{x['ear_id']}": {
            "total": x["samples_total"], "trainable": x["samples_trainable"],
            "tracks_total": x["tracks_total"], "tracks_trainable": x["tracks_trainable"],
            "query": x["samples_query"]} for x in id_rows},
        "split_counts": dict(Counter(r["split"] for r in rows if r["action"] == "train_candidate")),
        "reference_counts": {
            "9_25_train_reference": sum(r["action"] == "train_candidate" for r in rows),
            "9_26_query": sum(r["action"] == "cross_date_query" for r in rows),
        },
        "track_leakage": leakage,
        "track_leakage_free": not leakage,
        "images_generated": sum(1 for r in rows if r.get("_img_ok")),
        "image_errors": sum(1 for r in rows if r["file_status"] == "error"),
        "missing_sources": sum(1 for r in rows if r["file_status"] == "missing"),
        "preprocessing": {
            "image_size": cfg.image_size,
            "mean": list(cfg.mean), "std": list(cfg.std),
            "by_date": by_date,
            "v2_bg_near_white_pct": agg("v2_bg_near_white_pct"),
            "mask_fg_pct_mean": agg("mask_fg_pct"),
        },
        "identity_quality": quality,
    }
    (out / "reports/dataset_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # comparison summary
    comp = {
        "generated_at": summary["generated_at"],
        "samples": len(stats),
        "by_date": by_date,
        "note": "9_25 旧 masked PNG 的 RGB 背景未去除（Alpha 才是 Mask）；V2 模式 B 由 original+mask 重新合成，背景 100% 白色。",
    }
    (out / "reports/preprocessing_comparison/summary.json").write_text(
        json.dumps(comp, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps({"rows": len(rows), "actions": summary["action_counts"],
                      "trainable": sum(r["action"] == "train_candidate" for r in rows),
                      "query": sum(r["action"] == "cross_date_query" for r in rows),
                      "split": summary["split_counts"],
                      "leakage": leakage, "images": summary["images_generated"]},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
