#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""9_25 奶牛视觉图库质量与身份一致性检查（只读图库/特征/绑定结果）。

输出全部写入 reports/gallery_quality/9_25/：
    index.html
    gallery_quality_summary.csv
    identity_quality_summary.csv
    outlier_samples.csv
    possible_identity_conflicts.csv
    contact_sheets/{ear_id}.jpg

不修改任何原始图像、Mask、特征、metadata 或绑定结果。
重复运行会覆盖本目录下的报告文件。
"""

from __future__ import annotations

import argparse
import csv
import math
import os
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def _path_env(key: str, default: Path) -> Path:
    value = os.environ.get(key)
    return Path(value) if value else default


PROJECT = Path(__file__).resolve().parents[1]
GALLERY = _path_env("GQ_GALLERY", PROJECT / "data/cow_visual_gallery/9_25")
FEATURE_INDEX = _path_env("GQ_FEATURE_INDEX", PROJECT / "data/features/9_25/index")
C3_DIR = _path_env("GQ_C3_DIR", PROJECT / "outputs/02_bindings/C3_current")
SEG_DIR = _path_env("GQ_SEG_DIR", PROJECT / "outputs/01_segmentation/9_25")
IDENTITY_REGISTRY = _path_env("COW_EAR_TAG_REGISTRY_PATH",
    Path(os.environ.get("COW_EAR_TAG_PROJECT_ROOT", "/data1/cow_multiview_new/cow_ear_tag_detection"))
    / "ear_id_candidates/9_25/confirmed_ear_ids.csv")
OUT = _path_env("GQ_OUT", PROJECT / "reports/gallery_quality/9_25")

# 质量阈值（仅用于筛查，不用于判定身份）
SMALL_IMAGE_MIN = 96
LOW_FOREGROUND_RATIO = 0.15
BLUR_THRESHOLD = 60.0
DARK_THRESHOLD = 40.0
BRIGHT_THRESHOLD = 220.0
HIGH_BG_RATIO = 0.65
MEDIUM_BG_RATIO = 0.40
CROSS_ID_SIM_THRESHOLD = 0.995
OUTLIER_ABS_SIM = 0.90
OUTLIER_Z = 3.5
CLUSTER_SILHOUETTE_MIN = 0.60

# 人工浏览联系表后的补充观察（不改变任何原始状态）
VISUAL_NOTES = {
    "0659": "人工浏览：7 个完整样本外观一致；f27190 缺图，未计入一致性分析",
    "0675": "人工浏览：f4880/f6910 为近景或遮挡样本，建议人工复核",
    "0700": "人工浏览：f40260/f40760 为白色近景样本，与主组黑白花样本差异明显",
    "0770": "f3770 为特殊样本，ambiguous 状态与 alternatives 候选已保留",
    "0915": "人工浏览：组内包含多组明显不同外观；f13110 的 Mask 与原图牛体不对应，疑似错误绑定",
    "1006": "人工浏览：f9390 为白色牛，与主组黑白花样本差异明显；f12550 近景存疑",
}

FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
]

FIELDS = [
    "ear_id", "sample_id", "video_name", "frame_idx", "track_id", "instance_id",
    "original_crop_exists", "masked_crop_exists", "mask_exists",
    "image_width", "image_height", "mask_area_ratio", "foreground_coverage",
    "image_blur_score", "brightness_mean", "mask_components",
    "background_contamination_status",
    "binding_status", "conflict_status", "sample_status", "quality_status",
    "candidate_score", "complete_sample", "high_quality", "suspicious",
    "issue_reason", "feature_exists", "special_note",
]


def read_csv(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def resolve_local(value: str) -> Path | None:
    if not value:
        return None
    p = Path(value)
    return p if p.is_absolute() else PROJECT / p


def load_ears() -> list[str]:
    rows = read_csv(IDENTITY_REGISTRY)
    ears = [r["ear_id"] for r in rows if r.get("ear_id")]
    if not ears:
        ears = sorted(p.name for p in GALLERY.iterdir() if p.is_dir())
    return ears


def load_metadata(ears: list[str]) -> list[dict]:
    rows = []
    for ear in ears:
        meta = GALLERY / ear / "metadata.csv"
        if not meta.is_file():
            continue
        for r in read_csv(meta):
            r.setdefault("ear_id", ear)
            r["_ear"] = ear
            rows.append(r)
    return rows


def imread_bgr(path: Path | None):
    if path is None or not path.is_file():
        return None
    try:
        return cv2.imread(str(path), cv2.IMREAD_COLOR)
    except Exception:
        return None


def imread_mask(path: Path | None):
    if path is None or not path.is_file():
        return None
    try:
        m = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        return None if m is None else (m > 127).astype(np.uint8)
    except Exception:
        return None


def analyze_sample(row: dict, feature_ids: set[str]) -> dict:
    ear = row["ear_id"]
    sid = row["sample_id"]
    p_orig = resolve_local(row.get("local_original_crop", "")) or (
        GALLERY / ear / "original_crops" / f"{sid}.jpg")
    p_masked = resolve_local(row.get("local_masked_crop", "")) or (
        GALLERY / ear / "masked_crops" / f"{sid}.png")
    p_mask = resolve_local(row.get("local_mask", "")) or (
        GALLERY / ear / "masks" / f"{sid}.png")

    flags: list[str] = []
    orig = imread_bgr(p_orig)
    masked = imread_bgr(p_masked)
    mask = imread_mask(p_mask)

    if orig is None:
        flags.append("missing_or_unreadable_original")
        base = masked
    else:
        base = orig
    if masked is None:
        flags.append("missing_or_unreadable_masked")
    if mask is None:
        flags.append("missing_or_unreadable_mask")

    h, w = (base.shape[:2] if base is not None else (0, 0))
    mask_area_ratio = 0.0
    foreground_coverage = 0.0
    components = 0
    if mask is not None and w and h:
        if mask.shape[:2] != (h, w):
            mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
        fg = int(mask.sum())
        mask_area_ratio = fg / float(w * h) if w * h else 0.0
        ys, xs = np.nonzero(mask)
        if len(xs):
            bw = int(xs.max() - xs.min() + 1)
            bh = int(ys.max() - ys.min() + 1)
            foreground_coverage = fg / float(max(1, bw * bh))
        n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        min_area = max(30, int(0.01 * max(fg, 1)))
        components = sum(1 for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= min_area)

    gray = None
    if base is not None:
        gray = cv2.cvtColor(base, cv2.COLOR_BGR2GRAY)
    blur = float(cv2.Laplacian(gray, cv2.CV_64F).var()) if gray is not None else 0.0
    brightness = float(gray.mean()) if gray is not None else 0.0

    if w and h and min(w, h) < SMALL_IMAGE_MIN:
        flags.append("small_image")
    if mask is not None and mask_area_ratio < LOW_FOREGROUND_RATIO:
        flags.append("low_foreground_ratio")
    if components > 1:
        flags.append("multi_component_mask")
    if gray is not None and blur < BLUR_THRESHOLD:
        flags.append("blurry")
    if gray is not None and brightness < DARK_THRESHOLD:
        flags.append("too_dark")
    if gray is not None and brightness > BRIGHT_THRESHOLD:
        flags.append("too_bright")

    non_fg = 1.0 - mask_area_ratio if mask is not None else 1.0
    if mask is None or components >= 3 or mask_area_ratio < 0.25 or (
            components == 2 and mask_area_ratio < 0.40):
        bg_status = "high"
    elif components == 2 or mask_area_ratio < 0.35:
        bg_status = "medium"
    else:
        bg_status = "low"
    if bg_status == "high":
        flags.append("high_background_contamination")
    elif bg_status == "medium":
        flags.append("medium_background_contamination")

    binding = row.get("binding_status", "")
    sample_status = row.get("sample_status", "")
    quality = row.get("quality_status", "")
    conflict = row.get("conflict_status", "")
    body = row.get("ear_bbox", "")
    if body and not str(body).strip():
        body = ""

    status_reasons = []
    if binding and binding != "candidate":
        status_reasons.append(f"binding_{binding}")
    if sample_status and sample_status != "provisional":
        status_reasons.append(f"sample_{sample_status}")
    if quality and quality != "candidate":
        status_reasons.append(f"phase_b_{quality}")
    if conflict and conflict not in ("none", ""):
        status_reasons.append(f"conflict_{conflict}")

    complete = all(x is not None for x in (orig, masked, mask))
    status_ok = (binding == "candidate" and sample_status == "provisional"
                 and quality == "candidate" and conflict in ("none", ""))
    high_quality = complete and not flags and status_ok
    suspicious = (not complete) or bool(flags) or not status_ok

    special = ""
    if ear == "0770" and "_f3770_" in sid:
        special = ("SPECIAL 0770 f3770: ambiguous Top-1; non-Top1 alternatives "
                   "r2_i01 retained in outputs/03_visual_database/9_25/alternatives/0770/f3770")

    return {
        "ear_id": ear, "sample_id": sid,
        "video_name": row.get("video_name", "9_25"),
        "frame_idx": row.get("frame_idx", ""), "track_id": row.get("track_id", ""),
        "instance_id": row.get("instance_id", ""),
        "original_crop_exists": str(p_orig.is_file()).lower(),
        "masked_crop_exists": str(p_masked.is_file()).lower(),
        "mask_exists": str(p_mask.is_file()).lower(),
        "image_width": w, "image_height": h,
        "mask_area_ratio": round(mask_area_ratio, 6),
        "foreground_coverage": round(foreground_coverage, 6),
        "image_blur_score": round(blur, 2),
        "brightness_mean": round(brightness, 2),
        "mask_components": components,
        "background_contamination_status": bg_status,
        "binding_status": binding, "conflict_status": conflict,
        "sample_status": sample_status, "quality_status": quality,
        "candidate_score": row.get("candidate_score", ""),
        "complete_sample": str(complete).lower(),
        "high_quality": str(high_quality).lower(),
        "suspicious": str(suspicious).lower(),
        "issue_reason": ";".join(flags + status_reasons),
        "feature_exists": str(sid in feature_ids).lower(),
        "special_note": special,
        "_paths": {"original": p_orig, "masked": p_masked, "mask": p_mask},
    }


def load_features():
    npz = FEATURE_INDEX / "features.npz"
    if not npz.is_file():
        return {}, {}, {}
    d = np.load(npz, allow_pickle=True)
    X = np.nan_to_num(np.asarray(d["X"], dtype=np.float32))
    ids = [str(x) for x in d["sample_ids"]]
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    unit = X / norms
    vec = {sid: unit[i] for i, sid in enumerate(ids)}
    by_ear = defaultdict(list)
    for sid in ids:
        ear = sid.split("_", 1)[0]
        by_ear[ear].append(sid)
    return vec, by_ear, {sid: X[i] for i, sid in enumerate(ids)}


def identity_analysis(rows: list[dict], ears: list[str]):
    vec, by_ear_feat, _ = load_features()
    complete = {r["sample_id"] for r in rows if r.get("complete_sample") == "true"}

    def ids_of(ear):
        return [s for s in by_ear_feat.get(ear, []) if s in complete and s in vec]

    outliers = []
    ear_stats = {}
    for ear in ears:
        ids = ids_of(ear)
        n = len(ids)
        if n == 0:
            ear_stats[ear] = {"n": 0, "mean": "", "min": "", "strong": 0,
                              "moderate": 0, "outliers": set()}
            continue
        M = np.stack([vec[s] for s in ids])
        S = M @ M.T
        np.fill_diagonal(S, -1.0)
        nn = S.max(axis=1) if n > 1 else np.ones(n)
        loo = []
        for i, sid in enumerate(ids):
            peers = [j for j in range(n) if j != i]
            if peers:
                c = M[peers].sum(axis=0)
                norm = np.linalg.norm(c)
                c = c / norm if norm else c
                loo.append(float(np.dot(M[i], c)))
            else:
                loo.append(1.0)
        loo = np.array(loo)

        strong_ids, moderate_ids = set(), set()
        for i, sid in enumerate(ids):
            strong = (n >= 3) and (nn[i] < 0.70 or loo[i] < 0.60)
            moderate = (n >= 3) and not strong and (nn[i] < 0.80 or loo[i] < 0.75)
            if strong:
                strong_ids.add(sid)
            elif moderate:
                moderate_ids.add(sid)
            if strong or moderate:
                outliers.append({
                    "ear_id": ear, "sample_id": sid,
                    "severity": "strong" if strong else "moderate",
                    "nearest_neighbor_similarity": round(float(nn[i]), 6),
                    "cosine_to_leave_one_out_centroid": round(float(loo[i]), 6),
                    "ear_mean_similarity": round(float(loo.mean()), 6),
                    "ear_std": round(float(loo.std()), 6),
                    "reasons": ("strong_feature_outlier" if strong else "moderate_feature_outlier"),
                })

        ear_stats[ear] = {
            "n": n, "mean": float(loo.mean()), "min": float(loo.min()),
            "strong": len(strong_ids), "moderate": len(moderate_ids),
            "outliers": strong_ids | moderate_ids, "subcluster": [], "silhouette": "",
        }
        if n >= 5:
            try:
                from sklearn.cluster import KMeans
                from sklearn.metrics import silhouette_score
                lab = KMeans(n_clusters=2, n_init=20, random_state=0).fit_predict(M)
                if len(set(lab)) == 2:
                    sil = float(silhouette_score(M, lab, metric="cosine"))
                    counts = Counter(int(x) for x in lab)
                    minority_label, minority_n = counts.most_common()[-1]
                    if sil >= CLUSTER_SILHOUETTE_MIN and minority_n <= 2:
                        ear_stats[ear]["silhouette"] = round(sil, 4)
                        ear_stats[ear]["subcluster"] = [
                            ids[i] for i in range(n) if int(lab[i]) == minority_label]
            except Exception:
                pass

    cross = []
    for i, a in enumerate(ears):
        sa = ids_of(a)
        if not sa:
            continue
        for b in ears[i + 1:]:
            sb = ids_of(b)
            if not sb:
                continue
            best = (-1.0, "", "")
            for x in sa:
                for y in sb:
                    s = float(np.dot(vec[x], vec[y]))
                    if s > best[0]:
                        best = (s, x, y)
            cross.append({
                "ear_a": a, "ear_b": b, "sample_a": best[1], "sample_b": best[2],
                "cosine_similarity": round(best[0], 6),
                "n_samples_a": len(sa), "n_samples_b": len(sb),
            })
    cross.sort(key=lambda x: x["cosine_similarity"], reverse=True)
    return ear_stats, outliers, cross


def font(size: int, bold: bool = False):
    for p in FONT_CANDIDATES:
        if Path(p).is_file() and (("Bold" in p) == bold):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    for p in FONT_CANDIDATES:
        if Path(p).is_file():
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


def make_thumb(path: Path | None, size=(240, 170), is_mask=False):
    canvas = Image.new("RGB", size, (245, 245, 245))
    if path is None or not path.is_file():
        d = ImageDraw.Draw(canvas)
        d.rectangle([0, 0, size[0] - 1, size[1] - 1], outline=(200, 0, 0), width=2)
        d.text((10, size[1] // 2 - 8), "MISSING", fill=(180, 0, 0), font=font(16, True))
        return canvas
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        return make_thumb(None, size, is_mask)
    if img.ndim == 3 and img.shape[2] == 4:
        alpha = img[:, :, 3:4] / 255.0
        rgb = img[:, :, :3].astype(np.float32) * alpha + 255.0 * (1 - alpha)
        img = rgb.astype(np.uint8)[:, :, ::-1]
    if is_mask:
        if img.ndim == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        img = (img > 127).astype(np.uint8) * 255
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    else:
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        else:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(img)
    pil.thumbnail(size, Image.LANCZOS)
    canvas.paste(pil, ((size[0] - pil.width) // 2, (size[1] - pil.height) // 2))
    return canvas


def wrap_text(draw, text: str, fnt, max_width: int) -> list[str]:
    text = str(text).replace(";", "; ")
    lines, cur = [], ""
    for word in text.split():
        cand = (cur + " " + word).strip()
        if draw.textlength(cand, font=fnt) <= max_width:
            cur = cand
        else:
            if cur:
                lines.append(cur)
            cur = word
    if cur:
        lines.append(cur)
    return lines


def make_contact_sheet(ear: str, rows: list[dict], summary: dict, out_path: Path):
    thumb_w, thumb_h = 240, 170
    col_x = [12, 12 + thumb_w + 10, 12 + 2 * (thumb_w + 10)]
    text_x = col_x[2] + thumb_w + 20
    row_h = 212
    width = text_x + 680
    height = 86 + max(1, len(rows)) * row_h + 10
    sheet = Image.new("RGB", (width, height), "white")
    d = ImageDraw.Draw(sheet)
    title_f = font(24, True)
    head_f = font(16, True)
    body_f = font(14)
    small_f = font(12)

    d.rectangle([0, 0, width, 72], fill=(28, 42, 58))
    d.text((16, 12), f"Ear ID {ear}", fill="white", font=title_f)
    d.text((16, 46), f"samples={summary['total_samples']}  complete={summary['complete_samples']}  "
                     f"high_quality={summary['high_quality_samples']}  suspicious={summary['suspicious_samples']}  "
                     f"status={summary['identity_consistency_status']}",
           fill=(210, 220, 230), font=small_f)
    d.text((width - 360, 24), "original | masked | mask", fill=(210, 220, 230), font=small_f)

    for i, r in enumerate(rows):
        y = 82 + i * row_h
        bg = (248, 250, 252) if i % 2 == 0 else (255, 255, 255)
        d.rectangle([0, y - 4, width, y + row_h - 6], fill=bg)
        paths = r["_paths"]
        for j, (key, is_mask) in enumerate([("original", False), ("masked", False), ("mask", True)]):
            thumb = make_thumb(paths[key], (thumb_w, thumb_h), is_mask)
            sheet.paste(thumb, (col_x[j], y + 4))
        d.text((text_x, y + 2), r["sample_id"], fill=(20, 30, 40), font=head_f)
        d.text((text_x, y + 28),
               f"binding={r['binding_status']}  sample={r['sample_status']}  "
               f"phaseB={r['quality_status']}  score={r['candidate_score']}",
               fill=(40, 60, 80), font=body_f)
        d.text((text_x, y + 50),
               f"size={r['image_width']}x{r['image_height']}  mask_ratio={r['mask_area_ratio']:.3f}  "
               f"fg_cov={r['foreground_coverage']:.3f}  blur={r['image_blur_score']:.1f}  "
               f"bright={r['brightness_mean']:.1f}",
               fill=(40, 60, 80), font=body_f)
        d.text((text_x, y + 72),
               f"bg_contamination={r['background_contamination_status']}  "
               f"components={r['mask_components']}  complete={r['complete_sample']}  "
               f"high_quality={r['high_quality']}",
               fill=(40, 60, 80), font=body_f)
        if r["issue_reason"]:
            issue_lines = wrap_text(d, f"issues: {r['issue_reason']}", small_f, width - text_x - 16)
            for k, line in enumerate(issue_lines[:4]):
                d.text((text_x, y + 96 + k * 15), line, fill=(170, 20, 20), font=small_f)
        if r["special_note"]:
            special_lines = wrap_text(d, r["special_note"], small_f, width - text_x - 16)
            for k, line in enumerate(special_lines[:2]):
                d.text((text_x, y + 158 + k * 15), line, fill=(180, 80, 0), font=small_f)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, quality=88)
    return out_path


def write_html(ears, summaries, sample_rows, cross, out_dir: Path, generated_at: str):
    def esc(s):
        return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

    rows_html = []
    cards = []
    for ear in ears:
        s = summaries[ear]
        status = s["identity_consistency_status"]
        color = {
            "consistent": "#1b7f3a", "needs_review": "#b26a00",
            "identity_inconsistent": "#b00020", "insufficient_samples": "#6b6b6b",
        }.get(status, "#333")
        rows_html.append(
            f"<tr><td><a href='contact_sheets/{ear}.jpg'>{ear}</a></td>"
            f"<td>{s['total_samples']}</td><td>{s['complete_samples']}</td>"
            f"<td>{s['high_quality_samples']}</td><td>{s['suspicious_samples']}</td>"
            f"<td style='color:{color};font-weight:600'>{status}</td>"
            f"<td>{s['mean_intra_similarity']}</td><td>{esc(s['notes'])}</td></tr>")
        cards.append(
            f"<div class='card'><h3>Ear ID {ear}</h3>"
            f"<a href='contact_sheets/{ear}.jpg'><img src='contact_sheets/{ear}.jpg' alt='{ear}'></a>"
            f"<p>总样本 {s['total_samples']} / 完整 {s['complete_samples']} / 高质量 {s['high_quality_samples']} / 可疑 {s['suspicious_samples']}</p>"
            f"<p>身份一致性：<b style='color:{color}'>{status}</b></p>"
            f"<p><a href='contact_sheets/{ear}.jpg'>打开联系表</a></p></div>")

    cross_rows = "".join(
        f"<tr><td>{c['ear_a']}</td><td>{c['ear_b']}</td><td>{c['cosine_similarity']}</td>"
        f"<td>{esc(c['sample_a'])}</td><td>{esc(c['sample_b'])}</td></tr>"
        for c in cross[:20]) or "<tr><td colspan='5'>无超过阈值的跨 ID 高相似样本对</td></tr>"

    html = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<title>9_25 奶牛视觉图库质量检查</title>
<style>
body{{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Arial,sans-serif;margin:0;background:#f4f6f8;color:#1f2933}}
header{{background:#1c2a3a;color:#fff;padding:24px 32px}}
header h1{{margin:0 0 8px;font-size:24px}} header p{{margin:0;color:#cbd5e1}}
main{{padding:24px 32px 64px}} h2{{margin-top:32px}}
table{{border-collapse:collapse;width:100%;background:#fff;box-shadow:0 1px 3px rgba(0,0,0,.08)}}
th,td{{border-bottom:1px solid #e5e7eb;padding:9px 10px;text-align:left;font-size:13px;vertical-align:top}}
th{{background:#eef2f6;font-weight:600}} tr:hover td{{background:#f8fafc}}
.cards{{display:grid;grid-template-columns:repeat(auto-fill,minmax(340px,1fr));gap:16px;margin-top:12px}}
.card{{background:#fff;border-radius:8px;padding:12px;box-shadow:0 1px 3px rgba(0,0,0,.08)}}
.card h3{{margin:0 0 8px;font-size:16px}} .card img{{width:100%;height:auto;border:1px solid #e5e7eb;border-radius:4px}}
.card p{{margin:6px 0;font-size:13px}}
.note{{background:#fff7e6;border-left:4px solid #d48806;padding:12px 16px;margin:16px 0;font-size:13px;line-height:1.6}}
a{{color:#1769aa;text-decoration:none}} a:hover{{text-decoration:underline}}
</style></head><body>
<header><h1>9_25 奶牛视觉图库质量与身份一致性检查</h1>
<p>生成时间：{generated_at} · 样本数：{len(sample_rows)} · 仅使用现有图库/Mask/C3/特征，未重跑模型</p></header>
<main>
<div class="note">
<b>使用边界：</b>本报告只做质量筛查与一致性提示。特征相似度仅用于发现异常，不能证明两头牛是同一头；
不自动合并 Ear ID、不自动修改 Ear ID、不把 C3 Top-1 升级为 verified。
ambiguous / conflict / track_has_conflict 的原始状态保留在 CSV 中。0770 的 f3770 样本保留 ambiguous 与 alternatives 警示。
</div>
<h2>15 个 Ear ID 汇总</h2>
<table><thead><tr><th>Ear ID</th><th>总样本</th><th>完整</th><th>高质量</th><th>可疑</th>
<th>身份一致性</th><th>组内平均相似度</th><th>备注</th></tr></thead><tbody>
{''.join(rows_html)}
</tbody></table>
<h2>跨 Ear ID 最高相似度（Top 20，仅供核查）</h2>
<table><thead><tr><th>Ear A</th><th>Ear B</th><th>最大余弦</th><th>样本 A</th><th>样本 B</th></tr></thead>
<tbody>{cross_rows}</tbody></table>
<h2>联系表</h2>
<div class="cards">{''.join(cards)}</div>
<h2>明细文件</h2>
<ul>
<li><a href="gallery_quality_summary.csv">gallery_quality_summary.csv</a>（逐样本质量指标）</li>
<li><a href="identity_quality_summary.csv">identity_quality_summary.csv</a>（逐 Ear ID 汇总）</li>
<li><a href="outlier_samples.csv">outlier_samples.csv</a>（疑似离群样本）</li>
<li><a href="possible_identity_conflicts.csv">possible_identity_conflicts.csv</a>（疑似跨 ID 冲突）</li>
</ul>
</main></body></html>"""
    (out_dir / "index.html").write_text(html, encoding="utf-8")


def main():
    global PROJECT, GALLERY, FEATURE_INDEX, C3_DIR, SEG_DIR, IDENTITY_REGISTRY, OUT
    ap = argparse.ArgumentParser(description="9_25 图库质量与身份一致性检查")
    ap.add_argument("--project", default=str(PROJECT))
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--cross-threshold", type=float, default=CROSS_ID_SIM_THRESHOLD)
    args = ap.parse_args()

    PROJECT = Path(args.project).resolve()
    GALLERY = _path_env("GQ_GALLERY", PROJECT / "data/cow_visual_gallery/9_25")
    FEATURE_INDEX = _path_env("GQ_FEATURE_INDEX", PROJECT / "data/features/9_25/index")
    C3_DIR = _path_env("GQ_C3_DIR", PROJECT / "outputs/02_bindings/C3_current")
    SEG_DIR = _path_env("GQ_SEG_DIR", PROJECT / "outputs/01_segmentation/9_25")
    IDENTITY_REGISTRY = _path_env("COW_EAR_TAG_REGISTRY_PATH",
        Path(os.environ.get("COW_EAR_TAG_PROJECT_ROOT", "/data1/cow_multiview_new/cow_ear_tag_detection"))
        / "ear_id_candidates/9_25/confirmed_ear_ids.csv")
    OUT = Path(args.out).resolve()
    if os.environ.get("GQ_DISABLE_NOTES") == "1":
        VISUAL_NOTES.clear()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "contact_sheets").mkdir(parents=True, exist_ok=True)

    ears = load_ears()
    rows = load_metadata(ears)
    feature_ids = set()
    npz = FEATURE_INDEX / "features.npz"
    if npz.is_file():
        feature_ids = {str(x) for x in np.load(npz, allow_pickle=True)["sample_ids"]}

    analyses = []
    for r in rows:
        try:
            analyses.append(analyze_sample(r, feature_ids))
        except Exception as e:
            analyses.append({
                "ear_id": r.get("ear_id", ""), "sample_id": r.get("sample_id", ""),
                "video_name": r.get("video_name", ""), "frame_idx": r.get("frame_idx", ""),
                "track_id": r.get("track_id", ""), "instance_id": r.get("instance_id", ""),
                "original_crop_exists": "false", "masked_crop_exists": "false", "mask_exists": "false",
                "image_width": 0, "image_height": 0, "mask_area_ratio": 0,
                "foreground_coverage": 0, "image_blur_score": 0, "brightness_mean": 0,
                "mask_components": 0, "background_contamination_status": "unknown",
                "binding_status": r.get("binding_status", ""), "conflict_status": r.get("conflict_status", ""),
                "sample_status": r.get("sample_status", ""), "quality_status": r.get("quality_status", ""),
                "candidate_score": r.get("candidate_score", ""), "complete_sample": "false",
                "high_quality": "false", "suspicious": "true",
                "issue_reason": f"analysis_error:{type(e).__name__}", "feature_exists": "false",
                "special_note": "", "_paths": {"original": None, "masked": None, "mask": None},
                "_loo_sim": "",
            })

    ear_stats, outliers, cross = identity_analysis(analyses, ears)
    outlier_ids = {o["sample_id"] for o in outliers}
    for a in analyses:
        if a["sample_id"] in outlier_ids:
            a["suspicious"] = "true"
            a["issue_reason"] = ";".join(
                x for x in [a.get("issue_reason", ""), "identity_outlier"] if x)

    summaries = {}
    for ear in ears:
        subset = [a for a in analyses if a["ear_id"] == ear]
        complete = sum(1 for a in subset if a["complete_sample"] == "true")
        high = sum(1 for a in subset if a["high_quality"] == "true")
        suspicious = sum(1 for a in subset if a["suspicious"] == "true" or a["sample_id"] in outlier_ids)
        st = ear_stats.get(ear, {"n": 0, "mean": "", "min": "", "strong": 0,
                                 "moderate": 0, "outliers": set()})
        n_feat = st["n"]
        n_strong = st["strong"]
        n_mod = st["moderate"]
        n_out = len(st["outliers"])
        if n_feat < 4:
            status = "insufficient_samples"
        elif n_strong >= 2:
            status = "identity_inconsistent"
        elif n_strong == 1 or n_mod > 0:
            status = "needs_review"
        elif st["mean"] != "" and st["mean"] < 0.85:
            status = "needs_review"
        else:
            status = "consistent"

        note_parts = []
        if n_feat < 4:
            note_parts.append("可用特征样本<4，无法可靠评估组内一致性")
        if n_strong:
            note_parts.append(f"{n_strong} 个强特征离群样本")
        if n_mod:
            note_parts.append(f"{n_mod} 个中度特征离群样本")
        if st.get("subcluster"):
            note_parts.append(
                f"特征子群与主组分离（silhouette={st['silhouette']}）：" + ",".join(st["subcluster"]))
            if status == "consistent":
                status = "needs_review"
        if n_feat >= 4 and st["mean"] != "" and st["mean"] < 0.85 and not n_strong and not n_mod:
            note_parts.append("组内平均相似度偏低，可能受姿态/光照影响")
        if ear in VISUAL_NOTES:
            note_parts.append(VISUAL_NOTES[ear])
        incomplete = [a["sample_id"] for a in subset if a["complete_sample"] != "true"]
        if incomplete:
            note_parts.append("缺失文件：" + ";".join(incomplete))
        if any(a["background_contamination_status"] == "high"
               and a["complete_sample"] == "true" for a in subset):
            note_parts.append("存在高背景污染样本")
        summaries[ear] = {
            "ear_id": ear, "total_samples": len(subset), "complete_samples": complete,
            "high_quality_samples": high, "suspicious_samples": suspicious,
            "identity_consistency_status": status,
            "mean_intra_similarity": (round(st["mean"], 6) if st["mean"] != "" else ""),
            "min_intra_similarity": (round(st["min"], 6) if st["min"] != "" else ""),
            "outlier_count": n_out,
            "notes": "；".join(note_parts) if note_parts else "无明显异常",
        }

    # CSV 输出
    write_csv(OUT / "gallery_quality_summary.csv", analyses, FIELDS)
    summary_fields = ["ear_id", "total_samples", "complete_samples", "high_quality_samples",
                      "suspicious_samples", "identity_consistency_status",
                      "mean_intra_similarity", "min_intra_similarity", "outlier_count", "notes"]
    write_csv(OUT / "identity_quality_summary.csv",
              [summaries[e] for e in ears], summary_fields)
    write_csv(OUT / "outlier_samples.csv", outliers,
              ["ear_id", "sample_id", "severity", "nearest_neighbor_similarity",
               "cosine_to_leave_one_out_centroid", "ear_mean_similarity",
               "ear_std", "reasons"])

    conflicts = [c for c in cross if c["cosine_similarity"] >= args.cross_threshold]
    write_csv(OUT / "possible_identity_conflicts.csv", conflicts,
              ["ear_a", "ear_b", "sample_a", "sample_b", "cosine_similarity",
               "n_samples_a", "n_samples_b"])
    write_csv(OUT / "cross_id_similarity_top.csv", cross[:30],
              ["ear_a", "ear_b", "sample_a", "sample_b", "cosine_similarity",
               "n_samples_a", "n_samples_b"])

    # 联系表
    for ear in ears:
        subset = [a for a in analyses if a["ear_id"] == ear]
        make_contact_sheet(ear, subset, summaries[ear], OUT / "contact_sheets" / f"{ear}.jpg")

    generated_at = datetime.now().astimezone().isoformat(timespec="seconds")
    write_html(ears, summaries, analyses, cross, OUT, generated_at)

    print(f"ears={len(ears)} samples={len(analyses)} outliers={len(outliers)} "
          f"cross_pairs>={args.cross_threshold}: {len(conflicts)}")
    for ear in ears:
        s = summaries[ear]
        print(f"{ear}: total={s['total_samples']} complete={s['complete_samples']} "
              f"high={s['high_quality_samples']} suspicious={s['suspicious_samples']} "
              f"status={s['identity_consistency_status']} mean_sim={s['mean_intra_similarity']}")
    if cross:
        print("top cross-ID similarities:")
        for c in cross[:8]:
            print(f"  {c['ear_a']}-{c['ear_b']}: {c['cosine_similarity']}")


if __name__ == "__main__":
    main()
