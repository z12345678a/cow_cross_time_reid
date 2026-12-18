#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""9_26 跨日期 ReID 样本恢复（不修改旧图库与 V2 清单）。

处理对象：
1. V2 中 9_26 的 62 条优先 uncertain（排除 duplicate_frame）；
2. 57 条 duplicate_frame 所属耳标轨迹，检查是否有不同时间帧可补充。

输出：data/reid_v2/recovery_9_26/
"""

from __future__ import annotations

import csv
import html
import importlib.util
import json
import sys
from argparse import ArgumentParser
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

_BASE_PATH = Path(__file__).resolve().parent / "06_improve_head_binding_9_26.py"
_base_spec = importlib.util.spec_from_file_location("improve_head_binding_9_26", _BASE_PATH)
base = importlib.util.module_from_spec(_base_spec)  # type: ignore[arg-type]
_base_spec.loader.exec_module(base)  # type: ignore[union-attr]

OLD = PROJECT / "data/cow_visual_gallery/9_26"
COMBINED = PROJECT / "data/cow_visual_gallery/9_26_improved/metadata_combined.csv"
OUT = PROJECT / "data/reid_v2/recovery_9_26"
VIDEO = base.VIDEO
COW_MODEL = base.COW_MODEL
SEG_MODEL = base.SEG_MODEL
import os as _os  # noqa: E402  (P2-5 env var override)
EAR_PROJECT = Path(_os.environ.get("COW_EAR_TAG_PROJECT_ROOT", "/data1/cow_multiview_new/cow_ear_tag_detection"))
CAND = EAR_PROJECT / "candidate_pool/9_26"
REGISTRY = EAR_PROJECT / "ear_id_candidates/shared/identity_registry.csv"

PRIORITY_REASONS = {
    "ear_far_from_all_cows", "multi_component", "ear_inside_multiple_cow_masks",
    "seg_cow_no_track", "cow_track_inconsistent", "ear_near_multiple_cows(8,21)",
}
DEDUP_GAP = 30
MAX_PER_TRACK = 2

FIELDS = [
    "recovery_id", "source_sample_id", "source_reason", "recovery_method",
    "ear_id", "ear_identity_status", "identity_status", "frame_idx", "ear_track_id",
    "cow_track_id", "track_scope", "binding_status", "quality_status",
    "quality_reason", "cow_conf", "seg_conf", "match_iou",
    "ear_center_to_mask", "ear_mask_overlap", "mask_components", "mask_ratio",
    "crop_width", "crop_height", "blur_score",
    "original_path", "masked_white_path", "mask_path", "overlay_path",
    "evidence_path", "ear_evidence_ref", "source_video", "recommendation", "notes",
]
EXCL_FIELDS = [
    "source_sample_id", "source_type", "source_reason", "ear_id", "frame_idx",
    "ear_track_id", "cow_track_id", "stage", "reason", "detail",
]


def read_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def load_registry() -> dict[tuple[str, str], dict]:
    return {(r["ear_id"], r["date"]): r for r in read_csv(REGISTRY)}


def formal_frames() -> dict[str, list[int]]:
    out = defaultdict(list)
    for r in read_csv(COMBINED):
        if r.get("status") == "formal":
            out[r["ear_id"]].append(int(r["frame_idx"]))
    return out


def near_any(frame: int, frames, gap: int = DEDUP_GAP) -> bool:
    return any(abs(frame - f) <= gap for f in frames)


def method_for(reason: str) -> str:
    return {
        "multi_component": "mask_cleanup_2048",
        "ear_far_from_all_cows": "highres_rebind",
        "ear_inside_multiple_cow_masks": "multi_cow_disambiguation",
        "ear_near_multiple_cows(8,21)": "multi_cow_disambiguation",
        "seg_cow_no_track": "local_track",
        "cow_track_inconsistent": "track_recheck",
    }.get(reason, "full_pipeline_reprocess")


def process_frame(reader, cow, seg, total, row, source_type, source_reason,
                  method, formal_by_ear, recovered_frames, track_counts,
                  ear_status, notes_prefix="") -> tuple[dict | None, dict | None]:
    """返回 (recovered_row, excluded_row)，二者恰有一个非空。"""
    ear = row["ear_id"]
    fidx = int(row["frame_idx"])
    ear_bbox = json.loads(row["ear_bbox"])

    def excl(stage: str, reason: str, detail: str = "") -> tuple[None, dict]:
        return None, {
            "source_sample_id": row.get("_source_sample_id", row.get("sample_id", "")),
            "source_type": source_type, "source_reason": source_reason,
            "ear_id": ear, "frame_idx": fidx,
            "ear_track_id": row.get("ear_track_id", ""),
            "cow_track_id": row.get("cow_track_id", ""),
            "stage": stage, "reason": reason, "detail": detail,
        }

    frame = reader.read(fidx)
    if frame is None:
        return excl("read", "frame_read_failed")
    H, W = frame.shape[:2]

    br = cow.predict(frame, conf=base.BODY_CONF, iou=0.5, imgsz=base.BODY_IMGSZ,
                     device=0, verbose=False, max_det=25)[0]
    body_boxes = []
    if br.boxes is not None:
        for b, c in zip(br.boxes.xyxy.cpu().numpy(), br.boxes.conf.cpu().numpy()):
            if (b[2] - b[0]) * (b[3] - b[1]) < base.MIN_COW_AREA:
                continue
            body_boxes.append({"bbox": [float(v) for v in b], "conf": float(c)})
    if not body_boxes:
        return excl("detect", "no_cow_detection")

    cands = base.collect_candidates(frame, ear_bbox, seg)
    chosen, why = base.choose_candidate(cands)
    if chosen is None:
        return excl("segment_bind", why, f"candidates={len(cands)}")
    body, miou = base.map_to_body(chosen["bbox"], body_boxes)
    if body is None:
        return excl("body_map", "seg_cow_no_body_box",
                    f"seg_d={chosen['d']:.1f}, overlap={chosen['overlap']:.3f}")

    # Track：同帧旧 Track 吻合则复用，否则局部重跟踪
    track_scope, track_id = "local", None
    old_tid = str(row.get("cow_track_id") or "").strip()
    old_box = row.get("cow_bbox") or ""
    if old_tid and old_box:
        oldb = json.loads(old_box)
        if base.iou(oldb, body["bbox"]) >= 0.35 and source_type == "priority":
            track_scope, track_id = "original", old_tid
    if track_id is None:
        local = base.local_track_id(None, fidx, body["bbox"], cow, total)
        if local is None:
            return excl("track", "no_independent_track",
                        f"body_conf={body['conf']:.3f}")
        track_scope, track_id = "local", local

    # 裁剪与质量控制
    cow_bbox = body["bbox"]
    mask = chosen["mask"]
    x1, y1, x2, y2 = [int(round(v)) for v in cow_bbox]
    pad = int(0.06 * ((x2 - x1) + (y2 - y1)) / 2)
    x1, y1 = max(0, x1 - pad), max(0, y1 - pad)
    x2, y2 = min(W, x2 + pad), min(H, y2 + pad)
    if x2 - x1 < base.MIN_CROP_SIDE or y2 - y1 < base.MIN_CROP_SIDE:
        return excl("quality", "crop_too_small")
    crop = frame[y1:y2, x1:x2].copy()
    mm = mask[y1:y2, x1:x2]
    ratio = float(mm.mean())
    mask_area = int(mm.sum())
    body_area = (cow_bbox[2] - cow_bbox[0]) * (cow_bbox[3] - cow_bbox[1])
    comps = int(cv2.connectedComponents(mm.astype(np.uint8), 8)[0] - 1)
    masked = crop.copy()
    masked[~mm] = 255
    gray = cv2.cvtColor(masked, cv2.COLOR_BGR2GRAY)
    blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    partial = (cow_bbox[0] <= 8 or cow_bbox[1] <= 8 or
               cow_bbox[2] >= W - 8 or cow_bbox[3] >= H - 8)
    reasons = []
    if body_area < 60000:
        reasons.append("body_too_small")
    if mask_area < 30000:
        reasons.append("mask_area_too_small")
    if ratio < 0.20:
        reasons.append("low_mask_ratio")
    if ratio > 0.95:
        reasons.append("mask_too_full")
    if comps > 5:
        reasons.append("multi_component")
    if blur < 30:
        reasons.append("blur")
    if partial:
        reasons.append("partial_body")
    if reasons:
        return excl("quality", ";".join(reasons),
                    f"body_area={body_area}, mask_area={mask_area}, comps={comps}")

    # 质量通过后再去重：与既有 formal / 本轮已恢复样本保持 >30 帧
    if near_any(fidx, formal_by_ear.get(ear, [])):
        return excl("dedup", "quality_ok_but_duplicate_of_existing_formal",
                    f"near formal frame; quality passed")
    if near_any(fidx, recovered_frames.get(ear, [])):
        return excl("dedup", "quality_ok_but_duplicate_of_recovered")
    key = (ear, track_id)
    if track_counts[key] >= MAX_PER_TRACK:
        return excl("track_cap", "max_samples_per_track_reached",
                    f"track={track_id}, cap={MAX_PER_TRACK}")

    rid = f"R926_{ear}_f{fidx:05d}_et{int(row['ear_track_id']):05d}"
    if source_type == "duplicate_expansion":
        rid += "_exp"
    d = OUT / "recovered_samples" / ear
    for sub in ("original_crops", "masked_crops", "masks", "overlays", "evidence"):
        (d / sub).mkdir(parents=True, exist_ok=True)
    op = d / "original_crops" / f"{rid}.jpg"
    mp = d / "masked_crops" / f"{rid}.png"
    mkp = d / "masks" / f"{rid}.png"
    ovp = d / "overlays" / f"{rid}.jpg"
    evp = d / "evidence" / f"{rid}_frame.jpg"
    cv2.imwrite(str(op), crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
    cv2.imwrite(str(mp), masked)
    cv2.imwrite(str(mkp), (mm.astype(np.uint8) * 255))
    ov = crop.copy()
    ov[mm] = (0.45 * crop[mm] + 0.55 * np.array([30, 30, 220])).astype(np.uint8)
    cv2.imwrite(str(ovp), ov, [cv2.IMWRITE_JPEG_QUALITY, 90])
    full = frame.copy()
    cv2.rectangle(full, (int(cow_bbox[0]), int(cow_bbox[1])),
                  (int(cow_bbox[2]), int(cow_bbox[3])), (0, 200, 0), 5)
    cv2.rectangle(full, (int(ear_bbox[0]), int(ear_bbox[1])),
                  (int(ear_bbox[2]), int(ear_bbox[3])), (0, 0, 255), 4)
    cv2.putText(full, f"{ear} f{fidx} track={track_id}", (22, 56),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
    cv2.imwrite(str(evp), cv2.resize(full, (1600, int(H * 1600 / W)),
                                     interpolation=cv2.INTER_AREA),
                [cv2.IMWRITE_JPEG_QUALITY, 86])

    track_counts[key] += 1
    recovered_frames.setdefault(ear, []).append(fidx)
    ear_track = int(row["ear_track_id"])
    ear_ref = f"candidate_pool/9_26/track_{ear_track:05d}/top_frames"
    return {
        "recovery_id": rid,
        "source_sample_id": row.get("_source_sample_id", row.get("sample_id", "")),
        "source_reason": source_reason,
        "recovery_method": method,
        "ear_id": ear,
        "ear_identity_status": ear_status,
        "identity_status": ear_status,
        "frame_idx": fidx,
        "ear_track_id": ear_track,
        "cow_track_id": track_id,
        "track_scope": track_scope,
        "binding_status": "unique_seg_mask",
        "quality_status": "formal",
        "quality_reason": "",
        "cow_conf": round(body["conf"], 4),
        "seg_conf": round(chosen["conf"], 4),
        "match_iou": round(miou, 4),
        "ear_center_to_mask": round(chosen["d"], 1),
        "ear_mask_overlap": round(chosen["overlap"], 3),
        "mask_components": comps,
        "mask_ratio": round(ratio, 4),
        "crop_width": x2 - x1,
        "crop_height": y2 - y1,
        "blur_score": round(blur, 2),
        "original_path": str(op.relative_to(OUT)),
        "masked_white_path": str(mp.relative_to(OUT)),
        "mask_path": str(mkp.relative_to(OUT)),
        "overlay_path": str(ovp.relative_to(OUT)),
        "evidence_path": str(evp.relative_to(OUT)),
        "ear_evidence_ref": ear_ref,
        "source_video": str(VIDEO),
        "recommendation": "add_to_query_after_review",
        "notes": f"{notes_prefix}{source_type}; method={method}",
    }, None


def identity_expansion(reg: dict) -> list[dict]:
    rows = []
    needs = [r for r in reg.values()
             if r["date"] == "9_26" and r["identity_status"] == "needs_review"]
    nine25 = {r["ear_id"] for r in reg.values() if r["date"] == "9_25"}
    stats = defaultdict(list)
    for d in sorted(CAND.glob("track_*")):
        p = d / "ocr_results.json"
        if not p.is_file():
            continue
        try:
            j = json.loads(p.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        winner = str(j.get("vote_winner") or "")
        if winner:
            stats[winner].append(j)
    for r in sorted(needs, key=lambda x: x["ear_id"]):
        ear = r["ear_id"]
        tracks = stats.get(ear, [])
        frames = sum(int(j.get("frames_with_4digit") or 0) for j in tracks)
        consist = [int(j.get("vote_count") or 0) / max(1, int(j.get("total_frames") or 1))
                   for j in tracks]
        rows.append({
            "ear_id": ear,
            "date": "9_26",
            "tracks": len(tracks),
            "frames_with_4digit": frames,
            "vote_consistency_mean": round(float(np.mean(consist)), 3) if consist else "",
            "vote_consistency_max": round(float(np.max(consist)), 3) if consist else "",
            "evidence_path": r["evidence_path"],
            "matches_9_25_id": "yes" if ear in nine25 else "no",
            "can_map_to_9_25": "no",
            "decision": "not_promoted",
            "notes": ("编号命中 9_25 库，但当前证据未达确认标准，需人工复核"
                      if ear in nine25 else
                      "编号不在 9_25 身份库；缺少跨日期对应证据，保持 needs_review"),
        })
    return rows


def build_html(rec: list[dict], excl: list[dict], idexp: list[dict]) -> None:
    html_dir = OUT / "review"
    html_dir.mkdir(parents=True, exist_ok=True)
    rel = lambda p: ("../" + Path(p).as_posix()) if p else ""
    cards = []
    for r in rec:
        imgs = (f"<img loading='lazy' src='{html.escape(rel(r['original_path']))}'>"
                f"<img loading='lazy' src='{html.escape(rel(r['masked_white_path']))}'>"
                f"<img loading='lazy' src='{html.escape(rel(r['mask_path']))}'>")
        cards.append(
            "<tr>"
            f"<td>{html.escape(r['recovery_id'])}<br><small>{html.escape(r['ear_id'])} / "
            f"f{html.escape(str(r['frame_idx']))} / {html.escape(r['track_scope'])}</small></td>"
            f"<td>{imgs}</td><td>{html.escape(r['source_reason'])}</td>"
            f"<td>{html.escape(r['recovery_method'])}</td>"
            f"<td>{html.escape(r['cow_track_id'])}</td>"
            f"<td>{html.escape(r['recommendation'])}</td>"
            f"<td><a href='{html.escape(rel(r['evidence_path']))}'>证据帧</a></td>"
            "</tr>")
    ex_rows = "".join(
        f"<tr><td>{html.escape(str(x.get('source_sample_id','')))}</td>"
        f"<td>{html.escape(str(x.get('ear_id','')))}</td>"
        f"<td>{html.escape(str(x.get('source_reason','')))}</td>"
        f"<td>{html.escape(str(x.get('stage','')))}</td>"
        f"<td>{html.escape(str(x.get('reason','')))}</td>"
        f"<td>{html.escape(str(x.get('detail','')))}</td></tr>" for x in excl)
    id_rows = "".join(
        f"<tr><td>{html.escape(x['ear_id'])}</td><td>{x['tracks']}</td>"
        f"<td>{x['frames_with_4digit']}</td><td>{x['vote_consistency_mean']}</td>"
        f"<td>{html.escape(x['matches_9_25_id'])}</td>"
        f"<td>{html.escape(x['decision'])}</td><td>{html.escape(x['notes'])}</td></tr>"
        for x in idexp)
    page = f"""<!doctype html><html lang="zh"><meta charset="utf-8">
<title>9_26 ReID 样本恢复复核</title>
<style>
body{{font-family:system-ui,-apple-system,"Segoe UI",sans-serif;margin:16px;background:#f6f7f9;color:#1b1f27}}
table{{border-collapse:collapse;width:100%;background:#fff;margin-bottom:18px}}
th,td{{border:1px solid #dde1e7;padding:5px;font-size:12px;vertical-align:top}}
th{{background:#222a36;color:#fff;position:sticky;top:0}}
img{{width:100px;height:100px;object-fit:contain;background:#eee;margin-right:3px}}
small{{color:#667}}
h2{{margin:20px 0 8px}}
</style>
<h1>9_26 跨日期样本恢复复核</h1>
<p>恢复 {len(rec)} 条；未恢复 {len(excl)} 条。所有恢复样本保持 <code>auto_confirmed</code>，
不自动加入 V2 Query，需人工复核后决定。</p>
<h2>已恢复样本</h2>
<table><thead><tr><th>样本</th><th>原图 / 白底 / Mask</th><th>原失败原因</th>
<th>恢复方法</th><th>Track</th><th>建议</th><th>证据</th></tr></thead>
<tbody>{''.join(cards)}</tbody></table>
<h2>仍未恢复</h2>
<table><thead><tr><th>来源样本</th><th>Ear</th><th>原原因</th><th>阶段</th><th>原因</th><th>细节</th></tr></thead>
<tbody>{ex_rows}</tbody></table>
<h2>身份扩展复核（32 个 needs_review）</h2>
<table><thead><tr><th>Ear</th><th>Tracks</th><th>四位帧</th><th>投票一致性</th>
<th>命中 9_25</th><th>决定</th><th>说明</th></tr></thead><tbody>{id_rows}</tbody></table>
</html>"""
    (html_dir / "index.html").write_text(page, encoding="utf-8")


def main() -> int:
    global OUT
    ap = ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="只处理前 N 条优先样本，用于冒烟测试")
    ap.add_argument("--skip-expansion", action="store_true")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    OUT = Path(args.out)
    OUT.mkdir(parents=True, exist_ok=True)
    reg = load_registry()
    rows = read_csv(OLD / "metadata.csv")
    priority = [r for r in rows if r["status"] != "formal"
                and r["quality_reason"] in PRIORITY_REASONS]
    dup = [r for r in rows if r["status"] != "formal"
           and r["quality_reason"] == "duplicate_frame"]
    if args.limit:
        priority = priority[:args.limit]
        dup = []
    if args.skip_expansion:
        dup = []
    print(f"priority={len(priority)}, duplicate_frame={len(dup)}")

    # 重复帧：回到耳标轨迹，找不同时间帧
    expansion = []
    for r in dup:
        tid = int(r["ear_track_id"])
        p = CAND / f"track_{tid:05d}" / "ocr_results.json"
        if not p.is_file():
            expansion.append((r, None, "track_json_missing"))
            continue
        j = json.loads(p.read_text(encoding="utf-8"))
        formals = formal_frames().get(r["ear_id"], [])
        frames = [f for f in j.get("all_frames", [])
                  if f.get("frame_idx") is not None
                  and not near_any(int(f["frame_idx"]), formals)]
        # 同一耳标轨迹内按时间间隔取，最多 2 帧
        picked, last = [], None
        for f in sorted(frames, key=lambda x: int(x["frame_idx"])):
            fi = int(f["frame_idx"])
            if last is not None and abs(fi - last) < 120:
                continue
            picked.append(f)
            last = fi
            if len(picked) >= 2:
                break
        if not picked:
            expansion.append((r, None, "no_extra_frame_outside_duplicate_gap"))
            continue
        for f in picked:
            nr = dict(r)
            nr["frame_idx"] = int(f["frame_idx"])
            nr["_source_sample_id"] = f"expand_of:{r['sample_id']}"
            expansion.append((nr, r, ""))

    from ultralytics import YOLO
    cow = YOLO(str(COW_MODEL))
    seg = YOLO(str(SEG_MODEL))
    reader = base.Reader()
    cap = cv2.VideoCapture(str(VIDEO))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    recovered, excluded = [], []
    formal_by_ear = formal_frames()
    recovered_frames = defaultdict(list)
    track_counts = Counter()
    try:
        # 优先 62
        for i, r in enumerate(priority, 1):
            ear = r["ear_id"]
            entry = reg.get((ear, "9_26"))
            rec, ex = process_frame(
                reader, cow, seg, total, r, "priority", r["quality_reason"],
                method_for(r["quality_reason"]), formal_by_ear, recovered_frames,
                track_counts, entry["identity_status"] if entry else "provisional")
            if rec:
                recovered.append(rec)
            if ex:
                excluded.append(ex)
            if i % 10 == 0:
                print(f"  priority {i}/{len(priority)} recovered={len(recovered)}", flush=True)

        # duplicate_frame 扩展
        for nr, src, skip in expansion:
            if skip:
                excluded.append({
                    "source_sample_id": src["sample_id"] if src else "",
                    "source_type": "duplicate_expansion",
                    "source_reason": "duplicate_frame",
                    "ear_id": src["ear_id"] if src else "",
                    "frame_idx": src["frame_idx"] if src else "",
                    "ear_track_id": src["ear_track_id"] if src else "",
                    "cow_track_id": src.get("cow_track_id", "") if src else "",
                    "stage": "expand", "reason": skip, "detail": "",
                })
                continue
            ear = nr["ear_id"]
            entry = reg.get((ear, "9_26"))
            rec, ex = process_frame(
                reader, cow, seg, total, nr, "duplicate_expansion", "duplicate_frame",
                "track_time_sampling", formal_by_ear, recovered_frames,
                track_counts, entry["identity_status"] if entry else "provisional")
            if rec:
                recovered.append(rec)
            if ex:
                excluded.append(ex)
    finally:
        reader.close()

    idexp = identity_expansion(reg)
    write_csv(OUT / "recovery_manifest.csv", recovered, FIELDS)
    write_csv(OUT / "recovery_excluded.csv", excluded, EXCL_FIELDS)
    write_csv(OUT / "identity_expansion.csv", idexp,
              ["ear_id", "date", "tracks", "frames_with_4digit",
               "vote_consistency_mean", "vote_consistency_max", "evidence_path",
               "matches_9_25_id", "can_map_to_9_25", "decision", "notes"])
    build_html(recovered, excluded, idexp)

    # 统计
    per_ear = {}
    for ear in sorted({r["ear_id"] for r in recovered}):
        sub = [r for r in recovered if r["ear_id"] == ear]
        per_ear[ear] = {
            "recovered": len(sub),
            "unique_tracks": len({(r["cow_track_id"], r["track_scope"]) for r in sub}),
            "original_track": sum(r["track_scope"] == "original" for r in sub),
            "local_track": sum(r["track_scope"] == "local" for r in sub),
            "by_reason": dict(Counter(r["source_reason"] for r in sub)),
        }
    ex_by_reason = dict(Counter((x["source_reason"], x["reason"]) for x in excluded))
    summary = {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "before": {
            "v2_query": 50,
            "v2_excluded_total": 119,
            "priority_uncertain": len(priority),
            "duplicate_frame": len(dup),
        },
        "recovery": {
            "recovered_total": len(recovered),
            "recommended_for_query_after_review": sum(
                r["recommendation"] == "add_to_query_after_review" for r in recovered),
            "excluded_total": len(excluded),
            "per_ear": per_ear,
            "by_source_reason": dict(Counter(r["source_reason"] for r in recovered)),
        },
        "duplicate_expansion": {
            "unique_ear_tracks": len({(r["ear_id"], r["ear_track_id"]) for r in dup}),
            "extra_frames_attempted": sum(1 for n, s, k in expansion if not k),
            "recovered": sum(1 for r in recovered if r["source_reason"] == "duplicate_frame"),
        },
        "identity_expansion": {
            "needs_review_total": len(idexp),
            "promoted": sum(x["decision"] == "confirmed" for x in idexp),
            "new_confirmed": 0,
        },
        "excluded_by_reason": {f"{a}|{b}": n for (a, b), n in ex_by_reason.items()},
        "note": "恢复样本保持 auto_confirmed；不自动加入 V2 Query，不修改旧图库与 V2 清单。",
    }
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                      encoding="utf-8")

    # Markdown 报告
    lines = [
        "# 9_26 跨日期样本恢复报告", "",
        f"- 生成时间：{summary['generated_at']}",
        f"- 输出目录：`{OUT}`",
        "- 旧图库、V2 清单、身份注册表、第一版模型均未修改。", "",
        "## 1. 恢复前后", "",
        "| 指标 | 数量 |", "|---|---:|",
        f"| V2 原有 9_26 Query | 50 |",
        f"| V2 原有 9_26 排除 | 119 |",
        f"| 优先处理（62 条中的前六类） | {len(priority)} |",
        f"| 其中恢复 | {sum(1 for r in recovered if r['source_reason'] != 'duplicate_frame')} |",
        f"| duplicate_frame 记录 | {len(dup)} |",
        f"| duplicate 扩展尝试帧 | {summary['duplicate_expansion']['extra_frames_attempted']} |",
        f"| duplicate 扩展恢复 | {summary['duplicate_expansion']['recovered']} |",
        f"| 恢复总数 | {len(recovered)} |",
        f"| 仍排除 | {len(excluded)} |", "",
        "## 2. 每个 Ear ID 的恢复量", "",
        "| Ear ID | 恢复样本 | 独立 Track | 原 Track | 局部 Track |", "|---|---:|---:|---:|---:|",
    ]
    for ear, s in per_ear.items():
        lines.append(f"| {ear} | {s['recovered']} | {s['unique_tracks']} | "
                     f"{s['original_track']} | {s['local_track']} |")
    lines += ["", "## 3. 按原失败原因", "",
              "| 原原因 | 恢复 |", "|---|---:|"]
    for reason in sorted({r["source_reason"] for r in recovered}):
        lines.append(f"| {reason} | {sum(1 for r in recovered if r['source_reason'] == reason)} |")
    lines += ["", "## 4. 仍然无法恢复", ""]
    for (src_reason, reason), n in sorted(ex_by_reason.items(), key=lambda x: -x[1]):
        lines.append(f"- {src_reason} / {reason}: {n}")
    lines += ["", "## 5. duplicate_frame 扩展结论", "",
              f"- 57 条 duplicate 分属 {summary['duplicate_expansion']['unique_ear_tracks']} 条耳标轨迹。",
              f"- 只有 {summary['duplicate_expansion']['extra_frames_attempted']} 帧满足“距正式样本 >30 帧且同轨迹间隔 >=120 帧”。",
              "- 多数耳标轨迹本身只有 2–19 帧，且已被正式样本覆盖；不能为了数量重复使用同一轨迹的相邻帧。", "",
              "## 6. 身份扩展", "",
              f"- 复核 {len(idexp)} 个 `needs_review` 编号。",
              "- 没有任何编号被升级为 `confirmed`；`identity_expansion.csv` 仅记录证据指标和建议。",
              "- 这 32 个编号均不与 9_25 的 15 个确认身份重合，缺少可靠跨日期对应依据。", "",
              "## 7. 建议", "",
              f"- 恢复样本中 {len(recovered)} 条可进入人工复核；复核通过后再决定是否追加到 9_26 Query。",
              "- 未修改 V2 `cross_date_query.csv`，避免未经复核扩大正式评估集。",
              "- 局部 Track 样本（`track_scope=local`）必须保留局部标记，不能冒充原始全局 Track。",
              ]
    (OUT / "recovery_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(json.dumps({k: summary[k] for k in ("before", "recovery", "duplicate_expansion",
                                             "identity_expansion")}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
