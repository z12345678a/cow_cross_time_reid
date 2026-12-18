#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""9_25 奶牛视觉图库最终静态查看器。

输出到 reports/gallery_quality/9_25/final_gallery/：
    index.html
    identity_summary.csv
    sample_manifest.csv
    binding_overview/index.html + {ear}/{sample_id}.jpg
    assets/style.css + samples/{ear}/*.jpg

只读取现有图库、质量报告、C3 绑定、Phase B Mask 和已有特征；
不重跑检测/OCR/分割/跟踪/C3，不修改任何原始数据。
"""

from __future__ import annotations

import csv
import json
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
GALLERY = _path_env("GV_GALLERY", PROJECT / "data/cow_visual_gallery/9_25")
FEATURE_INDEX = _path_env("GV_FEATURE_INDEX", PROJECT / "data/features/9_25/index")
C3_DIR = _path_env("GV_C3_DIR", PROJECT / "outputs/02_bindings/C3_current")
SEG_DIR = _path_env("GV_SEG_DIR", PROJECT / "outputs/01_segmentation/9_25")
EVIDENCE = _path_env("GV_EVIDENCE", PROJECT / "data/ear_tag_evidence/9_25")
IDENTITY_REGISTRY = _path_env("COW_EAR_TAG_REGISTRY_PATH",
    Path(os.environ.get("COW_EAR_TAG_PROJECT_ROOT", "/data1/cow_multiview_new/cow_ear_tag_detection"))
    / "ear_id_candidates/9_25/confirmed_ear_ids.csv")
QUALITY_DIR = _path_env("GV_QUALITY_DIR", PROJECT / "reports/gallery_quality/9_25")
ALT_DIR = _path_env("GV_ALT_DIR", PROJECT / "outputs/03_visual_database/9_25/alternatives")
OUT = _path_env("GV_OUT", QUALITY_DIR / "final_gallery")

EAR_IDS = ["0659", "0675", "0696", "0699", "0700", "0716", "0745",
           "0770", "0780", "0795", "0819", "0827", "0842", "0915", "1006"]

FONT_PATHS = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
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


def esc(s) -> str:
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


def parse_bbox(value):
    if not value:
        return None
    try:
        b = json.loads(value) if isinstance(value, str) else value
        if isinstance(b, (list, tuple)) and len(b) >= 4:
            return [float(b[0]), float(b[1]), float(b[2]), float(b[3])]
    except Exception:
        pass
    return None


def pil_font(size: int, bold: bool = False):
    for p in FONT_PATHS:
        if Path(p).is_file() and (("Bold" in p) == bold):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    for p in FONT_PATHS:
        if Path(p).is_file():
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


def open_image(path: Path | None, mask: bool = False):
    if path is None or not path.is_file():
        return None
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        return None
    if mask:
        if img.ndim == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        return (img > 127).astype(np.uint8) * 255
    if img.ndim == 3 and img.shape[2] == 4:
        alpha = img[:, :, 3:4].astype(np.float32) / 255.0
        img = img[:, :, :3].astype(np.float32) * alpha + 255.0 * (1 - alpha)
        img = img.astype(np.uint8)
    return img


def save_thumb(src: Path | None, dst: Path, size=(420, 315), mask=False, label="MISSING"):
    dst.parent.mkdir(parents=True, exist_ok=True)
    img = open_image(src, mask=mask)
    if img is None:
        canvas = Image.new("RGB", size, (238, 238, 238))
        d = ImageDraw.Draw(canvas)
        d.rectangle([0, 0, size[0] - 1, size[1] - 1], outline=(190, 40, 40), width=3)
        d.text((18, size[1] // 2 - 10), label, fill=(170, 20, 20), font=pil_font(20, True))
        canvas.save(dst, quality=88)
        return False
    if mask:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    else:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(img)
    pil.thumbnail(size, Image.LANCZOS)
    canvas = Image.new("RGB", size, (250, 250, 250))
    canvas.paste(pil, ((size[0] - pil.width) // 2, (size[1] - pil.height) // 2))
    canvas.save(dst, quality=88)
    return True


def compute_loo(rows: list[dict]) -> dict:
    npz = FEATURE_INDEX / "features.npz"
    if not npz.is_file():
        return {}
    data = np.load(npz, allow_pickle=True)
    X = np.nan_to_num(np.asarray(data["X"], dtype=np.float32))
    ids = [str(x) for x in data["sample_ids"]]
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    vec = {sid: X[i] / norms[i] for i, sid in enumerate(ids)}

    complete = {
        r["sample_id"] for r in rows
        if str(r.get("complete_sample", "")).lower() == "true"
        or r.get("file_status", "") == "complete"
    }
    by_ear = defaultdict(list)
    for sid in ids:
        if sid in complete:
            by_ear[sid.split("_", 1)[0]].append(sid)

    out = {}
    for ear, sids in by_ear.items():
        n = len(sids)
        if n < 2:
            continue
        M = np.stack([vec[s] for s in sids])
        for i, sid in enumerate(sids):
            peers = [j for j in range(n) if j != i]
            c = M[peers].sum(axis=0)
            norm = np.linalg.norm(c)
            c = c / norm if norm else c
            out[sid] = round(float(np.dot(M[i], c)), 4)
    return out


def display_flag(ear: str, status: str) -> str:
    if status == "identity_inconsistent":
        return "IDENTITY_INCONSISTENT"
    if ear == "0770":
        return "SPECIAL_F3770"
    if status == "insufficient_samples":
        return "INSUFFICIENT_SAMPLES"
    if status == "needs_review":
        return "NEEDS_REVIEW"
    return "OK"


def make_binding_image(row: dict, cands: list[dict], out_path: Path, identity_status: str):
    ear, sid = row["ear_id"], row["sample_id"]
    frame_idx = int(float(row["frame_idx"]))
    track = row["track_id"]
    inst = int(float(row["instance_id"]))
    bbox = parse_bbox(row.get("ear_bbox", ""))

    frame_path = EVIDENCE / ear / "full_frames" / Path(row.get("full_frame_path", "")).name
    if not frame_path.is_file():
        frame_path = Path(row.get("full_frame_path", ""))
    mask_path = SEG_DIR / "masks" / f"f{frame_idx}_i{inst:02d}.png"
    if not mask_path.is_file():
        mask_path = Path(row.get("source_mask_path", ""))

    frame = open_image(frame_path)
    mask = open_image(mask_path, mask=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if frame is not None and mask is not None:
        h, w = frame.shape[:2]
        if mask.shape[:2] != (h, w):
            mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
        scale = min(1.0, 1400.0 / max(w, 1))
        if scale < 1.0:
            nw, nh = int(w * scale), int(h * scale)
            frame = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA)
            mask = cv2.resize(mask, (nw, nh), interpolation=cv2.INTER_NEAREST)
        h, w = frame.shape[:2]

        tint = frame.copy()
        tint[mask > 0] = (255, 150, 0)
        frame = cv2.addWeighted(frame, 0.70, tint, 0.30, 0)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(frame, contours, -1, (255, 255, 0), 3)

        if bbox:
            x1, y1, x2, y2 = [int(v * scale) for v in bbox]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w - 1, x2), min(h - 1, y2)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 4)
            cv2.putText(frame, f"EAR {ear}", (x1, max(22, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        # alternatives 轮廓（橙色）
        for alt in cands[1:3]:
            alt_inst = int(float(alt.get("mask_instance_id", -1)))
            if alt_inst < 0:
                continue
            alt_path = SEG_DIR / "masks" / f"f{frame_idx}_i{alt_inst:02d}.png"
            alt_mask = open_image(alt_path, mask=True)
            if alt_mask is None:
                continue
            if alt_mask.shape[:2] != (h, w):
                alt_mask = cv2.resize(alt_mask, (w, h), interpolation=cv2.INTER_NEAREST)
            ac, _ = cv2.findContours(alt_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(frame, ac, -1, (0, 165, 255), 3)
            ys, xs = np.nonzero(alt_mask)
            if len(xs):
                cv2.putText(frame, f"alt r{alt.get('candidate_rank', '?')} i{alt_inst}",
                            (int(xs.min()), max(60, int(ys.min()) - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 165, 255), 2)

        lines = [
            sid,
            f"binding={row.get('binding_status','')}  score={row.get('candidate_score','')}  "
            f"quality={row.get('quality_status','')}  identity={identity_status}",
        ]
        if cands:
            top = cands[0]
            lines.append(f"candidates={len(cands)}  top1 i{int(float(top.get('mask_instance_id', -1))):02d} "
                         f"rank={top.get('candidate_rank','')} head={top.get('head_aware_score','')}")
            for alt in cands[1:3]:
                lines.append(f"alt rank{alt.get('candidate_rank','')} i{int(float(alt.get('mask_instance_id', -1))):02d} "
                             f"head={alt.get('head_aware_score','')} ({alt.get('binding_status','')})")
        if ear == "0770" and "_f3770_" in sid:
            lines.append("SPECIAL: ambiguous; Top1 retained; alternative r2_i01 kept")

        line_h = 26
        box_w = min(w - 20, 1000)
        box_h = line_h * len(lines) + 12
        overlay = frame.copy()
        cv2.rectangle(overlay, (8, 8), (8 + box_w, 8 + box_h), (0, 0, 0), -1)
        frame = cv2.addWeighted(overlay, 0.55, frame, 0.45, 0)
        for i, text in enumerate(lines):
            cv2.putText(frame, text, (18, 32 + i * line_h),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.58 if i == 0 else 0.5,
                        (255, 255, 255), 1 if i else 2, cv2.LINE_AA)
        cv2.imwrite(str(out_path), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        return "overlay_full_frame"

    # fallback: C3 panel
    panel = C3_DIR / "binding_review_panels" / ear / f"{ear}_f{frame_idx}_{track}.jpg"
    if not panel.is_file() and cands:
        panel = Path(cands[0].get("panel_path", ""))
    img = open_image(panel)
    if img is not None:
        h, w = img.shape[:2]
        scale = min(1.0, 1400.0 / max(w, 1))
        if scale < 1.0:
            img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(out_path), img, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        return "c3_panel_fallback"

    canvas = np.full((420, 800, 3), 238, dtype=np.uint8)
    cv2.putText(canvas, f"MISSING BINDING: {sid}", (20, 210),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (40, 40, 180), 2)
    cv2.imwrite(str(out_path), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    return "placeholder"


def write_css(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("""
:root{--ink:#1f2933;--muted:#64748b;--line:#e2e8f0;--bg:#f5f7fa;--card:#fff;
--ok:#18794e;--warn:#b45309;--danger:#b00020;--blue:#1769aa}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Arial,sans-serif}
header{background:#172433;color:#fff;padding:24px 32px}
header h1{margin:0 0 8px;font-size:26px} header p{margin:0;color:#c9d6e3;font-size:14px}
main{padding:22px 30px 70px}
h2{margin:30px 0 12px;font-size:21px} h3{margin:0 0 8px;font-size:17px}
a{color:var(--blue);text-decoration:none} a:hover{text-decoration:underline}
table{border-collapse:collapse;width:100%;background:var(--card);box-shadow:0 1px 3px rgba(0,0,0,.07)}
th,td{border-bottom:1px solid var(--line);padding:9px 10px;font-size:13px;text-align:left;vertical-align:top}
th{background:#edf2f7;font-weight:600} tr:hover td{background:#fafcff}
.badge{display:inline-block;padding:2px 8px;border-radius:999px;font-size:12px;font-weight:600;color:#fff}
.ok{background:var(--ok)} .warn{background:var(--warn)} .danger{background:var(--danger)} .caution{background:#8a5a00}
.banner{border-left:5px solid var(--blue);background:#fff;padding:12px 16px;margin:10px 0 16px;font-size:13px;line-height:1.6}
.banner.okb{border-color:var(--ok)} .banner.warnb{border-color:var(--warn)}
.banner.dangerb{border-color:var(--danger)} .banner.cautionb{border-color:#8a5a00}
.sample-card{display:grid;grid-template-columns:1.55fr 1fr;gap:14px;background:var(--card);border:1px solid var(--line);
border-radius:8px;padding:12px;margin:12px 0}
.sample-card.missing{outline:2px dashed var(--danger)}
.thumbs{display:grid;grid-template-columns:repeat(3,1fr);gap:8px}
.thumbs figure{margin:0} .thumbs img{width:100%;border:1px solid var(--line);border-radius:4px;background:#fff}
.thumbs figcaption{font-size:11px;color:var(--muted);text-align:center;margin-top:3px}
.meta p{margin:5px 0;font-size:12.5px;line-height:1.5;color:#334155}
.meta h4{margin:0 0 6px;font-size:14px;word-break:break-all}
.issue{color:var(--danger)} .special{color:var(--warn);font-weight:600}
.altbox{background:#fff8ed;border:1px solid #f0c36d;border-radius:6px;padding:8px;margin-top:8px}
.altbox img{width:31%;margin-right:1%;border:1px solid var(--line);border-radius:4px}
.binding-block{background:#fff;border:1px solid var(--line);border-radius:8px;padding:14px;margin:16px 0}
.binding-block img{width:100%;max-width:1400px;border:1px solid var(--line);border-radius:5px}
.nav{background:#fff;border:1px solid var(--line);border-radius:8px;padding:10px 14px;margin:12px 0;font-size:13px}
.nav a{margin-right:12px;white-space:nowrap}
.stats{display:flex;gap:14px;flex-wrap:wrap;margin:14px 0}
.stat{background:#fff;border:1px solid var(--line);border-radius:8px;padding:12px 18px;min-width:150px}
.stat b{display:block;font-size:24px}
.small{font-size:12px;color:var(--muted)}
""", encoding="utf-8")


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "assets" / "samples").mkdir(parents=True, exist_ok=True)
    (OUT / "binding_overview").mkdir(parents=True, exist_ok=True)
    write_css(OUT / "assets" / "style.css")

    identity_rows = {r["ear_id"]: r for r in read_csv(QUALITY_DIR / "identity_quality_summary.csv")}
    quality_rows = {r["sample_id"]: r for r in read_csv(QUALITY_DIR / "gallery_quality_summary.csv")}
    c3_rows = read_csv(C3_DIR / "binding_candidates.csv")
    c3_by = defaultdict(list)
    for r in c3_rows:
        try:
            key = (r["ear_id"], int(float(r["frame_idx"])), r["track_id"])
        except Exception:
            continue
        c3_by[key].append(r)
    for k in c3_by:
        c3_by[k].sort(key=lambda x: int(float(x.get("candidate_rank", 99))))
    review = {(r["ear_id"], int(float(r["frame_idx"])), r["track_id"]): r
              for r in read_csv(C3_DIR / "binding_review.csv") if r.get("frame_idx")}

    metadata = []
    for ear in EAR_IDS:
        for r in read_csv(GALLERY / ear / "metadata.csv"):
            r["_ear"] = ear
            metadata.append(r)
    loo = compute_loo(metadata)

    records = []
    alt_assets = {}
    for row in metadata:
        ear = row["ear_id"]
        sid = row["sample_id"]
        try:
            frame_idx = int(float(row["frame_idx"]))
            inst = int(float(row["instance_id"]))
        except Exception:
            frame_idx, inst = -1, -1
        track = row.get("track_id", "")
        q = quality_rows.get(sid, {})
        isum = identity_rows.get(ear, {})
        identity_status = isum.get("identity_consistency_status", "")

        cands = c3_by.get((ear, frame_idx, track), [])
        rev = review.get((ear, frame_idx, track), {})

        p_orig = PROJECT / row.get("local_original_crop", f"data/cow_visual_gallery/9_25/{ear}/original_crops/{sid}.jpg")
        p_masked = PROJECT / row.get("local_masked_crop", f"data/cow_visual_gallery/9_25/{ear}/masked_crops/{sid}.png")
        p_mask = PROJECT / row.get("local_mask", f"data/cow_visual_gallery/9_25/{ear}/masks/{sid}.png")

        rel_dir = Path("assets") / "samples" / ear
        o_ok = save_thumb(p_orig, OUT / rel_dir / f"{sid}_original.jpg", mask=False)
        m_ok = save_thumb(p_masked, OUT / rel_dir / f"{sid}_masked.jpg", mask=False)
        k_ok = save_thumb(p_mask, OUT / rel_dir / f"{sid}_mask.jpg", mask=True)

        bind_rel = Path("binding_overview") / ear / f"{sid}.jpg"
        visual_status = make_binding_image(row, cands, OUT / bind_rel, identity_status)

        special = row.get("special_note", "")
        if ear == "0770" and "_f3770_" in sid:
            special = "SPECIAL: f3770 ambiguous；Top-1 未升级；alternative r2_i01 已保留"
            a_dir = OUT / "binding_overview" / "0770" / "f3770_alternatives"
            a_dir.mkdir(parents=True, exist_ok=True)
            alt_files = []
            for name, mask in [("r2_i01_original.jpg", False), ("r2_i01_masked.png", False), ("r2_i01_mask.png", True)]:
                src = ALT_DIR / "0770" / "f3770" / name
                dst_name = name.replace(".png", ".jpg")
                save_thumb(src, a_dir / dst_name, mask=mask)
                alt_files.append(str(Path("binding_overview") / "0770" / "f3770_alternatives" / dst_name))
            alt_assets[sid] = alt_files

        complete = q.get("complete_sample", row.get("file_status") == "complete")
        if isinstance(complete, bool):
            complete = "true" if complete else "false"
        rec = {
            "ear_id": ear, "sample_id": sid, "video_name": row.get("video_name", "9_25"),
            "frame_idx": frame_idx, "track_id": track, "instance_id": inst,
            "original_thumb": str(rel_dir / f"{sid}_original.jpg"),
            "masked_thumb": str(rel_dir / f"{sid}_masked.jpg"),
            "mask_thumb": str(rel_dir / f"{sid}_mask.jpg"),
            "binding_image": str(bind_rel),
            "source_panel": (cands[0].get("panel_path", "") if cands else ""),
            "binding_status": row.get("binding_status", ""),
            "conflict_status": row.get("conflict_status", ""),
            "sample_status": row.get("sample_status", ""),
            "quality_status": row.get("quality_status", ""),
            "candidate_score": row.get("candidate_score", ""),
            "identity_status": identity_status,
            "loo_similarity": loo.get(sid, ""),
            "complete_sample": complete,
            "high_quality": q.get("high_quality", "false"),
            "suspicious": q.get("suspicious", "true"),
            "background_contamination_status": q.get("background_contamination_status", ""),
            "issue_reason": q.get("issue_reason", ""),
            "special_note": special,
            "binding_visual_status": visual_status,
            "candidate_count": len(cands) if cands else int(float(rev.get("candidate_count", 0) or 0)),
            "alternative_count": max(0, len(cands) - 1),
            "alternative_assets": ";".join(alt_assets.get(sid, [])),
            "_cands": cands,
        }
        records.append(rec)

    # identity_summary.csv
    identity_out = []
    for ear in EAR_IDS:
        subset = [r for r in records if r["ear_id"] == ear]
        isum = identity_rows.get(ear, {})
        status = isum.get("identity_consistency_status", "")
        identity_out.append({
            "ear_id": ear,
            "total_samples": len(subset),
            "complete_samples": sum(1 for r in subset if r["complete_sample"] == "true"),
            "high_quality_samples": sum(1 for r in subset if r["high_quality"] == "true"),
            "suspicious_samples": sum(1 for r in subset if r["suspicious"] == "true"),
            "identity_consistency_status": status,
            "mean_intra_similarity": isum.get("mean_intra_similarity", ""),
            "min_intra_similarity": isum.get("min_intra_similarity", ""),
            "outlier_count": isum.get("outlier_count", ""),
            "display_flag": display_flag(ear, status),
            "binding_images": sum(1 for r in subset if r["binding_visual_status"] != "placeholder"),
            "notes": isum.get("notes", ""),
        })
    write_csv(OUT / "identity_summary.csv", identity_out,
              ["ear_id", "total_samples", "complete_samples", "high_quality_samples",
               "suspicious_samples", "identity_consistency_status", "mean_intra_similarity",
               "min_intra_similarity", "outlier_count", "display_flag", "binding_images", "notes"])

    # sample_manifest.csv
    manifest_fields = ["ear_id", "sample_id", "video_name", "frame_idx", "track_id", "instance_id",
                       "original_thumb", "masked_thumb", "mask_thumb", "binding_image", "source_panel",
                       "binding_status", "conflict_status", "sample_status", "quality_status",
                       "candidate_score", "identity_status", "loo_similarity", "complete_sample",
                       "high_quality", "suspicious", "background_contamination_status",
                       "issue_reason", "special_note", "binding_visual_status", "candidate_count",
                       "alternative_count", "alternative_assets"]
    write_csv(OUT / "sample_manifest.csv",
              [{k: r[k] for k in manifest_fields} for r in records], manifest_fields)

    # ---------------- main index ----------------
    total = len(records)
    complete = sum(1 for r in records if r["complete_sample"] == "true")
    high = sum(1 for r in records if r["high_quality"] == "true")
    overlay_ok = sum(1 for r in records if r["binding_visual_status"] == "overlay_full_frame")
    panel_fb = sum(1 for r in records if r["binding_visual_status"] == "c3_panel_fallback")
    placeholder = sum(1 for r in records if r["binding_visual_status"] == "placeholder")

    nav = "".join(
        f"<a href='#ear-{e}'>{e}</a>" for e in EAR_IDS)

    summary_rows = []
    for s in identity_out:
        ear = s["ear_id"]
        flag = s["display_flag"]
        cls = ("danger" if flag == "IDENTITY_INCONSISTENT" else
               "warn" if flag == "INSUFFICIENT_SAMPLES" else
               "caution" if flag in ("NEEDS_REVIEW", "SPECIAL_F3770") else "ok")
        summary_rows.append(
            f"<tr><td><a href='#ear-{ear}'>{ear}</a></td><td>{s['total_samples']}</td>"
            f"<td>{s['complete_samples']}</td><td>{s['high_quality_samples']}</td>"
            f"<td>{s['suspicious_samples']}</td>"
            f"<td><span class='badge {cls}'>{esc(flag)}</span></td>"
            f"<td>{esc(s['identity_consistency_status'])}</td>"
            f"<td>{esc(s['mean_intra_similarity'])}</td>"
            f"<td><a href='#ear-{ear}'>查看</a> · "
            f"<a href='binding_overview/index.html#ear-{ear}'>绑定</a></td></tr>")

    sections = []
    for s in identity_out:
        ear = s["ear_id"]
        flag = s["display_flag"]
        cls = ("dangerb" if flag == "IDENTITY_INCONSISTENT" else
               "warnb" if flag == "INSUFFICIENT_SAMPLES" else
               "cautionb" if flag in ("NEEDS_REVIEW", "SPECIAL_F3770") else "okb")
        extra = ""
        if flag == "IDENTITY_INCONSISTENT":
            extra = " <b>该 ID 内部存在明显外观差异，不建议直接进入训练。</b>"
        elif ear == "0770":
            extra = " <b>f3770 为 ambiguous 特殊样本，Top-1 未升级，alternatives 已保留。</b>"
        elif flag == "INSUFFICIENT_SAMPLES":
            extra = " <b>样本数量不足，暂不适合用于训练/评估。</b>"
        elif s["high_quality_samples"] == 0:
            extra = " <b>暂无高质量样本，需先复核质量。</b>"
        cards = []
        for r in [x for x in records if x["ear_id"] == ear]:
            missing_cls = " missing" if r["complete_sample"] != "true" else ""
            issue = f"<p class='issue'>问题：{esc(r['issue_reason'])}</p>" if r["issue_reason"] else ""
            special = f"<p class='special'>{esc(r['special_note'])}</p>" if r["special_note"] else ""
            alt_html = ""
            if r["sample_id"] in alt_assets:
                imgs = "".join(
                    f"<img src='{esc(p)}' alt='alternative' loading='lazy'>"
                    for p in alt_assets[r["sample_id"]])
                alt_html = f"<div class='altbox'><b>Alternatives（保留原始候选，不自动确认）</b><br>{imgs}</div>"
            loo = r["loo_similarity"] if r["loo_similarity"] != "" else "—"
            cards.append(f"""
<div class="sample-card{missing_cls}">
  <div class="thumbs">
    <figure><img src="{esc(r['original_thumb'])}" loading="lazy" alt="original"><figcaption>original</figcaption></figure>
    <figure><img src="{esc(r['masked_thumb'])}" loading="lazy" alt="masked"><figcaption>masked</figcaption></figure>
    <figure><img src="{esc(r['mask_thumb'])}" loading="lazy" alt="mask"><figcaption>binary mask</figcaption></figure>
  </div>
  <div class="meta">
    <h4>{esc(r['sample_id'])}</h4>
    <p>frame={r['frame_idx']} · track={esc(r['track_id'])} · instance={r['instance_id']}</p>
    <p>binding=<b>{esc(r['binding_status'])}</b> · quality=<b>{esc(r['quality_status'])}</b> · sample={esc(r['sample_status'])}</p>
    <p>score={esc(r['candidate_score'])} · 组内相似度(LOO)={loo} · 背景={esc(r['background_contamination_status'])}</p>
    <p>完整={r['complete_sample']} · 高质量={r['high_quality']} · candidates={r['candidate_count']}</p>
    {issue}{special}
    <p><a href="binding_overview/index.html#sample-{esc(r['sample_id'])}">查看绑定可视化 →</a></p>
    {alt_html}
  </div>
</div>""")
        sections.append(f"""
<h2 id="ear-{ear}">Ear ID {ear}</h2>
<div class="banner {cls}">
  总样本 {s['total_samples']} · 完整 {s['complete_samples']} · 高质量 {s['high_quality_samples']} ·
  可疑 {s['suspicious_samples']} · 身份一致性 <b>{esc(s['identity_consistency_status'])}</b>{extra}
  <br><span class="small">{esc(s['notes'])}</span>
  <br><a href="binding_overview/index.html#ear-{ear}">查看该 ID 全部绑定可视化 →</a>
</div>
{''.join(cards)}""")

    html = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>9_25 奶牛视觉图库最终查看器</title>
<link rel="stylesheet" href="assets/style.css">
</head><body>
<header>
  <h1>9_25 奶牛视觉图库 · 最终可视化</h1>
  <p>生成时间：{datetime.now().astimezone().isoformat(timespec='seconds')} ·
  15 个 Ear ID · 仅使用现有图库/C3/Mask/特征，未重跑模型</p>
</header>
<main>
<div class="stats">
  <div class="stat"><b>15</b>Ear ID</div>
  <div class="stat"><b>{total}</b>展示样本</div>
  <div class="stat"><b>{complete}</b>完整样本</div>
  <div class="stat"><b>{high}</b>高质量样本</div>
  <div class="stat"><b>{overlay_ok}</b>绑定叠加图</div>
</div>
<div class="banner">
  <b>阅读说明：</b>所有样本仍为 provisional，未升级为 verified。身份一致性状态由质量报告自动计算并标记；
  0770 的 f3770 保留 ambiguous 与 alternatives；样本不足或无高质量样本的 ID 会单独提示。
  绑定可视化中：绿色框=耳标 bbox，青色轮廓=Top-1 牛体 Mask，橙色轮廓=alternative Mask。
</div>
<div class="nav">{nav}</div>
<h2>15 个 Ear ID 总览</h2>
<table><thead><tr><th>Ear ID</th><th>总样本</th><th>完整</th><th>高质量</th><th>可疑</th>
<th>展示标记</th><th>身份一致性</th><th>平均相似度</th><th>入口</th></tr></thead><tbody>
{''.join(summary_rows)}
</tbody></table>
{''.join(sections)}
<h2>其他入口</h2>
<ul>
<li><a href="binding_overview/index.html">绑定可视化总览（89 个样本）</a></li>
<li><a href="identity_summary.csv">identity_summary.csv</a></li>
<li><a href="sample_manifest.csv">sample_manifest.csv</a></li>
</ul>
</main></body></html>"""
    (OUT / "index.html").write_text(html, encoding="utf-8")

    # ---------------- binding overview ----------------
    blocks = []
    for ear in EAR_IDS:
        subset = [r for r in records if r["ear_id"] == ear]
        s = next(x for x in identity_out if x["ear_id"] == ear)
        flag = s["display_flag"]
        cls = ("dangerb" if flag == "IDENTITY_INCONSISTENT" else
               "warnb" if flag == "INSUFFICIENT_SAMPLES" else
               "cautionb" if flag in ("NEEDS_REVIEW", "SPECIAL_F3770") else "okb")
        inner = []
        for r in subset:
            rows = []
            for c in r["_cands"]:
                rows.append(
                    "<tr>"
                    f"<td>{esc(c.get('candidate_rank',''))}</td>"
                    f"<td>{esc(c.get('mask_instance_id',''))}</td>"
                    f"<td>{esc(c.get('head_aware_score',''))}</td>"
                    f"<td>{esc(c.get('mask_confidence',''))}</td>"
                    f"<td>{esc(c.get('mask_quality_status',''))}</td>"
                    f"<td>{esc(c.get('binding_status',''))}</td>"
                    f"<td>{esc(c.get('rejection_reason',''))}</td>"
                    "</tr>")
            table = ("<table><thead><tr><th>rank</th><th>instance</th><th>head score</th>"
                     "<th>mask conf</th><th>mask quality</th><th>status</th><th>note</th></tr></thead>"
                     "<tbody>" + "".join(rows) + "</tbody></table>") if rows else "<p class='small'>无 C3 候选行</p>"
            alt_html = ""
            if r["sample_id"] in alt_assets:
                imgs = "".join(
                    f"<figure style='display:inline-block;width:31%;margin:0 1% 0 0'>"
                    f"<img src='../{esc(p)}' style='width:100%;border:1px solid #e2e8f0;border-radius:4px' loading='lazy'>"
                    f"<figcaption class='small'>{esc(Path(p).name)}</figcaption></figure>"
                    for p in alt_assets[r["sample_id"]])
                alt_html = f"<div class='altbox'><b>0770 f3770 alternatives（r2_i01，未自动确认）</b><br>{imgs}</div>"
            special = f"<p class='special'>{esc(r['special_note'])}</p>" if r["special_note"] else ""
            inner.append(f"""
<div class="binding-block" id="sample-{esc(r['sample_id'])}">
  <h3>{esc(r['sample_id'])}</h3>
  <img src="../{esc(r['binding_image'])}" loading="lazy" alt="binding">
  <p class="small">binding={esc(r['binding_status'])} · quality={esc(r['quality_status'])} ·
  score={esc(r['candidate_score'])} · identity={esc(r['identity_status'])} ·
  visual={esc(r['binding_visual_status'])}</p>
  {special}{alt_html}
  {table}
</div>""")
        blocks.append(f"<h2 id='ear-{ear}'>Ear ID {ear}</h2>"
                      f"<div class='banner {cls}'>{esc(s['identity_consistency_status'])} · "
                      f"{esc(flag)} · 样本 {s['total_samples']}</div>{''.join(inner)}")

    bind_html = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>9_25 绑定可视化总览</title>
<link rel="stylesheet" href="../assets/style.css">
</head><body>
<header><h1>9_25 耳标—牛体绑定可视化</h1>
<p>绿色框=耳标 bbox · 青色轮廓=Top-1 Mask · 橙色轮廓=alternative Mask ·
共 {overlay_ok} 个全帧叠加、{panel_fb} 个 C3 审核图回退、{placeholder} 个缺失占位</p></header>
<main>
<div class="nav"><a href="../index.html">← 返回图库总览</a>
{''.join(f"<a href='#ear-{e}'>{e}</a>" for e in EAR_IDS)}</div>
{''.join(blocks)}
</main></body></html>"""
    (OUT / "binding_overview" / "index.html").write_text(bind_html, encoding="utf-8")

    print(f"ears={len(EAR_IDS)} samples={total} complete={complete} high_quality={high}")
    print(f"binding: overlay={overlay_ok} panel_fallback={panel_fb} placeholder={placeholder}")
    print(f"output={OUT}")
    for ear in EAR_IDS:
        s = next(x for x in identity_out if x["ear_id"] == ear)
        print(f"{ear}: total={s['total_samples']} complete={s['complete_samples']} "
              f"high={s['high_quality_samples']} flag={s['display_flag']}")


if __name__ == "__main__":
    build()
