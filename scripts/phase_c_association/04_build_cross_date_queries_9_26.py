#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""构建 9_26 跨日期 Query 集：复用已有耳标 OCR，独立运行牛体跟踪与分割。

只读 9_25 图库与 9_26 耳标证据，不修改任何原始数据。

流程：
1. 从 candidate_pool/9_26/*/ocr_results.json 读取已有耳标 OCR/检测记录；
2. 仅保留 9_25 图库中存在的 Ear ID，并按轨迹一致性筛选可靠帧；
3. 对 9_26 视频每 10 帧运行一次“牛体检测 + ByteTrack”（只用牛体检测器，不依赖耳标）；
4. 在选中帧把耳标 bbox 与牛体 bbox 绑定（唯一包含关系），丢弃歧义绑定；
5. 对绑定成功的牛体运行 COCO 牛体分割，保存牛体裁剪、Mask、叠加图；
6. 输出正式 Query、可疑样本与总清单。

输出：outputs/10_cross_date_925_926/
"""

from __future__ import annotations

import csv
import json
import math
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import argparse

import cv2
import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
import os as _os  # noqa: E402  (P2-5 env var override)
_BASE = Path(_os.environ.get("COW_EAR_TAG_PROJECT_ROOT", "/data1/cow_multiview_new/cow_ear_tag_detection"))
VIDEO = _BASE / "raw_videos/9_26.mp4"
CAND = _BASE / "candidate_pool/9_26"
COW_MODEL = Path("/data1/cow_multiview_new/cow_multiview_new/models/detector/yolov8s_cow.pt")
SEG_MODEL = PROJECT / "external/yolov8s-seg.pt"
GALLERY_TRAIN = PROJECT / "outputs/09_reid_baseline/train_manifest.csv"
OUT = PROJECT / "outputs/10_cross_date_925_926"
CROPS = OUT / "queries"
FRAMES = OUT / "evidence_frames"
UNCERTAIN_FRAMES = OUT / "uncertain_frames"

STRIDE = 10
COW_IMGSZ, COW_CONF, COW_IOU = 1280, 0.30, 0.50
SEG_IMGSZ, SEG_CONF = 1536, 0.30
MIN_COW_AREA = 8000
MIN_CROP_SIDE = 70
OCR_CONF_MIN = 0.90
DET_CONF_MIN = 0.45
TRACK_CONSISTENCY_MIN = 0.85
MAX_PER_EAR_TRACK = 3
FRAME_SPACING = 100
DEDUP_FRAME_GAP = 30

FIELDS = [
    "sample_id", "status", "ear_id", "cow_track_id", "ear_track_id", "frame_idx",
    "ear_bbox", "cow_bbox", "cow_conf", "ocr_digit", "ocr_conf", "det_conf",
    "track_consistency", "binding", "mask_source", "mask_ratio", "mask_components",
    "crop_width", "crop_height", "blur_score", "brightness", "quality_status",
    "quality_reason", "original_path", "masked_path", "mask_path", "overlay_path",
    "frame_path", "evidence_json", "source_video",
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


def bbox_contains(outer, inner, margin=0.02) -> bool:
    ox1, oy1, ox2, oy2 = outer
    ix1, iy1, ix2, iy2 = inner
    mx, my = (ox2 - ox1) * margin, (oy2 - oy1) * margin
    return ix1 >= ox1 - mx and iy1 >= oy1 - my and ix2 <= ox2 + mx and iy2 <= oy2 + my


def center_inside(outer, inner) -> bool:
    cx, cy = (inner[0] + inner[2]) / 2, (inner[1] + inner[3]) / 2
    return outer[0] <= cx <= outer[2] and outer[1] <= cy <= outer[3]


def iou(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def select_ear_frames(gallery_ids: set[str]) -> tuple[list[dict], dict]:
    candidates = []
    stats = defaultdict(lambda: {"tracks": set(), "good_frames": 0, "consistency": [],
                                 "votes": Counter()})
    for d in sorted(CAND.glob("track_*")):
        p = d / "ocr_results.json"
        if not p.is_file():
            continue
        try:
            j = json.loads(p.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        winner = j.get("vote_winner", "")
        if winner not in gallery_ids:
            continue
        frames = j.get("all_frames", [])
        digits = [f for f in frames if (f.get("ocr_digit") or "").strip()]
        winner_votes = sum(1 for f in digits if f["ocr_digit"] == winner)
        consistency = winner_votes / len(digits) if digits else 0.0
        stats[winner]["tracks"].add(j["track_id"])
        stats[winner]["consistency"].append(consistency)
        for f in digits:
            if len(f["ocr_digit"]) == 4:
                stats[winner]["votes"][f["ocr_digit"]] += 1
        if consistency < 0.60:
            continue
        good = [f for f in frames
                if f.get("ocr_digit") == winner
                and float(f.get("ocr_conf") or 0) >= OCR_CONF_MIN
                and float(f.get("det_conf") or 0) >= DET_CONF_MIN]
        good.sort(key=lambda f: (-float(f.get("ocr_conf") or 0), f["frame_idx"]))
        picked = []
        for f in good:
            if all(abs(int(f["frame_idx"]) - int(g["frame_idx"])) >= FRAME_SPACING for g in picked):
                picked.append(f)
            if len(picked) >= MAX_PER_EAR_TRACK:
                break
        for f in picked:
            stats[winner]["good_frames"] += 1
            candidates.append({
                "ear_id": winner,
                "ear_track_id": int(j["track_id"]),
                "frame_idx": int(f["frame_idx"]),
                "ear_bbox": [float(v) for v in f["bbox"]],
                "ocr_digit": f["ocr_digit"],
                "ocr_conf": float(f.get("ocr_conf") or 0),
                "det_conf": float(f.get("det_conf") or 0),
                "track_consistency": consistency,
                "evidence_json": str(p),
            })
    identity_ok = {}
    for ear, s in stats.items():
        mean_c = float(np.mean(s["consistency"])) if s["consistency"] else 0.0
        total_votes = sum(s["votes"].values())
        own_share = s["votes"].get(ear, 0) / total_votes if total_votes else 0.0
        other_share = 1.0 - own_share if total_votes else 0.0
        ok = (len(s["tracks"]) >= 2 and s["good_frames"] >= 3
              and own_share >= 0.70 and other_share < 0.30)
        identity_ok[ear] = {"eligible": ok, "tracks": len(s["tracks"]),
                            "good_frames": s["good_frames"], "mean_consistency": round(mean_c, 4),
                            "four_digit_vote_share": round(own_share, 4)}
    return candidates, identity_ok


def load_gallery_ids() -> set[str]:
    return {r["ear_id"] for r in read_csv(GALLERY_TRAIN)}


class SimpleTracker:
    """轻量 IoU 跟踪器：只依赖牛体检测框，与耳标是否可见无关。"""

    def __init__(self, iou_thr: float = 0.25, max_age: int = 6):
        self.iou_thr = iou_thr
        self.max_age = max_age
        self.tracks = {}
        self.next_id = 1
        self.call = 0

    def update(self, dets: list[dict]) -> list[dict]:
        self.call += 1
        for tid in list(self.tracks):
            if self.call - self.tracks[tid]["last"] > self.max_age:
                del self.tracks[tid]
        pairs = []
        for di, d in enumerate(dets):
            for tid, t in self.tracks.items():
                score = iou(d["bbox"], t["bbox"])
                if score >= self.iou_thr:
                    pairs.append((score, di, tid))
        pairs.sort(reverse=True)
        used_d, used_t = set(), set()
        for score, di, tid in pairs:
            if di in used_d or tid in used_t:
                continue
            used_d.add(di)
            used_t.add(tid)
            dets[di]["track_id"] = tid
            self.tracks[tid] = {"bbox": dets[di]["bbox"], "last": self.call}
        for di, d in enumerate(dets):
            if di in used_d:
                continue
            tid = self.next_id
            self.next_id += 1
            d["track_id"] = tid
            self.tracks[tid] = {"bbox": d["bbox"], "last": self.call}
        return dets


def run_tracking(candidates: list[dict], identity_ok: dict, max_frames: int | None = None) -> list[dict]:
    from ultralytics import YOLO

    by_frame = defaultdict(list)
    for c in candidates:
        if identity_ok.get(c["ear_id"], {}).get("eligible"):
            by_frame[c["frame_idx"]].append(c)
    selected = set(by_frame)
    print(f"selected frames: {len(selected)} across {len({c['ear_id'] for c in candidates if identity_ok.get(c['ear_id'],{}).get('eligible')})} identities")

    tracker_yaml = OUT / "bytetrack_stride10.yaml"
    tracker_yaml.unlink(missing_ok=True)

    cow = YOLO(str(COW_MODEL))
    seg = YOLO(str(SEG_MODEL))
    tracker = SimpleTracker(iou_thr=0.25, max_age=6)
    cap = cv2.VideoCapture(str(VIDEO))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    last_needed = min(total, max(selected) + STRIDE) if selected else total
    if max_frames:
        last_needed = min(last_needed, max_frames)
    print(f"video frames: {total}, will process up to {last_needed}, stride={STRIDE}")

    results = []
    i = 0
    while i < last_needed:
        ok, frame = cap.read()
        if not ok:
            # 解码损坏帧：跳过该帧并重新定位到下一个采样点
            pos = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
            nxt = max(i + 1, ((max(pos, i) // STRIDE) + 1) * STRIDE)
            cap.release()
            cap = cv2.VideoCapture(str(VIDEO))
            cap.set(cv2.CAP_PROP_POS_FRAMES, nxt - 1)
            i = nxt - 1
            continue
        i += 1
        if i % STRIDE != 0:
            continue
        r = cow.predict(frame, conf=COW_CONF, iou=COW_IOU, imgsz=COW_IMGSZ,
                        device=0, verbose=False, max_det=20)[0]
        dets = []
        if r.boxes is not None and len(r.boxes) > 0:
            for box, conf in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()):
                x1, y1, x2, y2 = [float(v) for v in box]
                if (x2 - x1) * (y2 - y1) < MIN_COW_AREA:
                    continue
                dets.append({"bbox": [x1, y1, x2, y2], "conf": float(conf)})
        tracker.update(dets)
        if i not in selected:
            if i % 2000 == 0:
                print(f"  processed frame {i}/{last_needed}, samples={len(results)}", flush=True)
            continue

        sr = seg.predict(frame, classes=[19], conf=SEG_CONF, iou=0.5, imgsz=SEG_IMGSZ,
                         device=0, verbose=False, max_det=20)[0]
        seg_inst = []
        if sr.boxes is not None and sr.masks is not None:
            for box, mask, conf in zip(sr.boxes.xyxy.cpu().numpy(),
                                       sr.masks.data.cpu().numpy(),
                                       sr.boxes.conf.cpu().numpy()):
                seg_inst.append({"bbox": [float(v) for v in box], "mask": mask,
                                 "conf": float(conf)})

        for c in by_frame[i]:
            results.append(bind_and_save(frame, i, c, dets, seg_inst))
        print(f"  hit frame {i}, total samples={len(results)}", flush=True)

    cap.release()
    return results


def bbox_gap(a, b) -> float:
    dx = max(a[0] - b[2], b[0] - a[2], 0.0)
    dy = max(a[1] - b[3], b[1] - a[3], 0.0)
    return math.hypot(dx, dy)


def save_preview(frame, sid, ear, frame_idx, ear_bbox, dets, tag) -> None:
    prev = frame.copy()
    for d in dets:
        b = d["bbox"]
        cv2.rectangle(prev, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 200, 0), 6)
    cv2.rectangle(prev, (int(ear_bbox[0]), int(ear_bbox[1])),
                  (int(ear_bbox[2]), int(ear_bbox[3])), (0, 0, 255), 4)
    cv2.putText(prev, f"{ear} f{frame_idx} {tag}", (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
    UNCERTAIN_FRAMES.mkdir(parents=True, exist_ok=True)
    small = cv2.resize(prev, (1280, int(prev.shape[0] * 1280 / prev.shape[1])),
                       interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(UNCERTAIN_FRAMES / f"{sid}.jpg"), small)


def bind_and_save(frame, frame_idx, cand, dets, seg_inst) -> dict:
    ear = cand["ear_id"]
    ear_bbox = cand["ear_bbox"]
    row = {
        "ear_id": ear, "frame_idx": frame_idx,
        "ear_track_id": cand["ear_track_id"],
        "ear_bbox": json.dumps([round(v, 1) for v in ear_bbox]),
        "ocr_digit": cand["ocr_digit"], "ocr_conf": round(cand["ocr_conf"], 4),
        "det_conf": round(cand["det_conf"], 4),
        "track_consistency": round(cand["track_consistency"], 4),
        "evidence_json": cand["evidence_json"], "source_video": str(VIDEO),
    }
    # 1. 耳标 bbox 与牛体 bbox 绑定（优先唯一包含；其次近距离头部关联）
    containing = [d for d in dets if center_inside(d["bbox"], ear_bbox)]
    containing.sort(key=lambda d: (d["bbox"][2] - d["bbox"][0]) * (d["bbox"][3] - d["bbox"][1]))
    binding = "unique"
    if not containing:
        gaps = sorted(((bbox_gap(d["bbox"], ear_bbox), d) for d in dets), key=lambda x: x[0])
        if not gaps:
            row.update(status="uncertain", binding="unbound", quality_reason="ear_not_in_any_cow")
            save_preview(frame, f"926_{ear}_f{frame_idx:05d}_unbound", ear, frame_idx, ear_bbox, dets, "NO_COW")
            return row
        g1, d1 = gaps[0]
        g2 = gaps[1][0] if len(gaps) > 1 else 1e9
        if g1 <= 100 and g2 >= max(2 * g1, g1 + 60):
            containing = [d1]
            binding = "nearby_head"
        else:
            row.update(status="uncertain", binding="unbound", quality_reason="ear_not_in_any_cow")
            save_preview(frame, f"926_{ear}_f{frame_idx:05d}_unbound", ear, frame_idx, ear_bbox, dets,
                         f"NEAREST_GAP_{g1:.0f}")
            return row
    best = containing[0]
    if len(containing) > 1:
        a1 = (best["bbox"][2] - best["bbox"][0]) * (best["bbox"][3] - best["bbox"][1])
        a2 = (containing[1]["bbox"][2] - containing[1]["bbox"][0]) * (containing[1]["bbox"][3] - containing[1]["bbox"][1])
        if a2 < a1 * 1.25:
            row.update(status="uncertain", binding="ambiguous",
                       quality_reason="ear_in_multiple_cows")
            save_preview(frame, f"926_{ear}_f{frame_idx:05d}_ambiguous", ear, frame_idx, ear_bbox, dets, "AMBIGUOUS")
            return row
    cow_bbox = best["bbox"]
    row.update(binding=binding, cow_track_id=best["track_id"],
               cow_bbox=json.dumps([round(v, 1) for v in cow_bbox]),
               cow_conf=round(best["conf"], 4))

    # 2. 牛体分割（按 IoU 匹配检测框）
    seg_match = None
    if seg_inst:
        seg_match = max(seg_inst, key=lambda s: iou(s["bbox"], cow_bbox))
        if iou(seg_match["bbox"], cow_bbox) < 0.45:
            seg_match = None
    if seg_match is not None:
        mask = seg_match["mask"] > 0.5
        if mask.shape != frame.shape[:2]:
            mask = cv2.resize(mask.astype(np.uint8), (frame.shape[1], frame.shape[0]),
                              interpolation=cv2.INTER_NEAREST) > 0
        mask_source = "seg"
    else:
        mask = np.ones(frame.shape[:2], dtype=bool)
        mask_source = "bbox_rect"

    # 3. 裁剪 + Mask
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in cow_bbox]
    pad = int(0.06 * ((x2 - x1) + (y2 - y1)) / 2)
    x1, y1 = max(0, x1 - pad), max(0, y1 - pad)
    x2, y2 = min(w, x2 + pad), min(h, y2 + pad)
    if x2 - x1 < MIN_CROP_SIDE or y2 - y1 < MIN_CROP_SIDE:
        row.update(status="uncertain", mask_source=mask_source,
                   quality_reason="crop_too_small")
        return row
    crop = frame[y1:y2, x1:x2].copy()
    m = mask[y1:y2, x1:x2]
    ratio = float(m.mean())
    components = int(cv2.connectedComponents(m.astype(np.uint8))[0] - 1)
    masked = crop.copy()
    masked[~m] = 255
    gray = cv2.cvtColor(masked, cv2.COLOR_BGR2GRAY)
    blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(gray.mean())

    sid = f"926_{ear}_f{frame_idx:05d}_ct{best['track_id']:05d}"
    out_dir = CROPS / ear
    out_dir.mkdir(parents=True, exist_ok=True)
    orig_p = out_dir / f"{sid}_original.jpg"
    masked_p = out_dir / f"{sid}_masked.png"
    mask_p = out_dir / f"{sid}_mask.png"
    overlay_p = out_dir / f"{sid}_overlay.jpg"
    cv2.imwrite(str(orig_p), crop)
    cv2.imwrite(str(masked_p), masked)
    cv2.imwrite(str(mask_p), (m.astype(np.uint8) * 255))
    ov = crop.copy()
    ov[m] = (0.45 * crop[m] + 0.55 * np.array([30, 30, 220])).astype(np.uint8)
    cv2.imwrite(str(overlay_p), ov)

    # 预览帧
    FRAMES.mkdir(parents=True, exist_ok=True)
    prev = frame.copy()
    cv2.rectangle(prev, (int(cow_bbox[0]), int(cow_bbox[1])), (int(cow_bbox[2]), int(cow_bbox[3])), (0, 200, 0), 6)
    cv2.rectangle(prev, (int(ear_bbox[0]), int(ear_bbox[1])), (int(ear_bbox[2]), int(ear_bbox[3])), (0, 0, 255), 4)
    cv2.putText(prev, f"{ear} f{frame_idx} cow_track={best['track_id']}",
                (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
    frame_p = FRAMES / f"{sid}.jpg"
    prev_small = cv2.resize(prev, (1280, int(prev.shape[0] * 1280 / prev.shape[1])),
                            interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(frame_p), prev_small)

    quality_reason = []
    if mask_source != "seg":
        quality_reason.append("mask_from_bbox")
    if ratio < 0.10:
        quality_reason.append("low_mask_ratio")
    if ratio > 0.95:
        quality_reason.append("mask_too_full")
    if components > 5:
        quality_reason.append("multi_component")
    if blur < 30:
        quality_reason.append("blur")
    quality_status = "candidate" if not quality_reason else "needs_review"
    h_frame, w_frame = frame.shape[:2]
    partial = (cow_bbox[0] <= 8 or cow_bbox[1] <= 8 or
               cow_bbox[2] >= w_frame - 8 or cow_bbox[3] >= h_frame - 8)
    status = "formal" if (mask_source == "seg" and ratio >= 0.10 and binding == "unique"
                          and not partial) else "uncertain"
    if binding == "nearby_head":
        quality_reason.append("binding_nearby_head")
    if partial:
        quality_reason.append("partial_body")
    row.update(status=status, mask_source=mask_source, mask_ratio=round(ratio, 4),
               mask_components=components, crop_width=x2 - x1, crop_height=y2 - y1,
               blur_score=round(blur, 2), brightness=round(brightness, 2),
               quality_status=quality_status, quality_reason=";".join(quality_reason),
               sample_id=sid, original_path=str(orig_p.relative_to(OUT)),
               masked_path=str(masked_p.relative_to(OUT)), mask_path=str(mask_p.relative_to(OUT)),
               overlay_path=str(overlay_p.relative_to(OUT)),
               frame_path=str(frame_p.relative_to(OUT)))
    return row


def refine(rows: list[dict]) -> list[dict]:
    """按耳标轨迹与牛体轨迹一致性、重复帧进行二次筛选。"""
    # 同一耳标轨迹多数票选牛体轨迹
    by_etrack = defaultdict(list)
    for r in rows:
        if r.get("cow_track_id") is not None:
            by_etrack[(r["ear_id"], r["ear_track_id"])].append(r)
    for key, items in by_etrack.items():
        votes = Counter(r["cow_track_id"] for r in items)
        major, n = votes.most_common(1)[0]
        for r in items:
            if r["cow_track_id"] != major:
                r["status"] = "uncertain"
                r["quality_reason"] = (r.get("quality_reason", "") + ";cow_track_inconsistent").strip(";")

    # 同一牛体轨迹出现多个耳标身份 → 冲突
    by_cow = defaultdict(list)
    for r in rows:
        if r.get("cow_track_id") is not None:
            by_cow[r["cow_track_id"]].append(r)
    for tid, items in by_cow.items():
        ears = {r["ear_id"] for r in items}
        if len(ears) > 1:
            for r in items:
                r["status"] = "uncertain"
                r["quality_reason"] = (r.get("quality_reason", "") + ";cow_track_multiple_ids").strip(";")

    # 去重：同一牛体轨迹帧距 <= 30，保留 OCR 置信度最高
    formal = [r for r in rows if r.get("status") == "formal"]
    others = [r for r in rows if r.get("status") != "formal"]
    formal.sort(key=lambda r: (r["cow_track_id"], r["frame_idx"], -float(r["ocr_conf"])))
    kept = []
    for r in formal:
        if kept and kept[-1]["cow_track_id"] == r["cow_track_id"] and \
                abs(int(kept[-1]["frame_idx"]) - int(r["frame_idx"])) <= DEDUP_FRAME_GAP:
            r["status"] = "uncertain"
            r["quality_reason"] = (r.get("quality_reason", "") + ";duplicate_frame").strip(";")
            others.append(r)
            continue
        kept.append(r)
    return kept + others


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="只做帧筛选，不运行牛体跟踪")
    ap.add_argument("--num-frames", type=int, default=None, help="仅处理视频前 N 帧（调试用）")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    CROPS.mkdir(parents=True, exist_ok=True)
    gallery_ids = load_gallery_ids()
    candidates, identity_ok = select_ear_frames(gallery_ids)
    print("identity evidence:", json.dumps(identity_ok, ensure_ascii=False))
    print("candidate frames:", len(candidates),
          "per ear:", dict(Counter(c["ear_id"] for c in candidates)))
    print("frame multiples of 10:",
          all(c["frame_idx"] % STRIDE == 0 for c in candidates))
    if args.dry_run:
        return 0

    rows = run_tracking(candidates, identity_ok, args.num_frames)
    rows = refine(rows)

    # 字段补齐
    for r in rows:
        for f in FIELDS:
            r.setdefault(f, "")
        r.setdefault("quality_reason", "")
        if not r.get("sample_id"):
            r["sample_id"] = f"926_{r['ear_id']}_f{int(r['frame_idx']):05d}_unbound"

    rows.sort(key=lambda r: (r["ear_id"], int(r["frame_idx"]), r.get("cow_track_id", 0)))
    write_csv(OUT / "cross_date_manifest.csv", rows, FIELDS)
    formal = [r for r in rows if r["status"] == "formal"]
    write_csv(OUT / "query_manifest.csv", formal, FIELDS)
    write_csv(OUT / "uncertain_queries.csv", [r for r in rows if r["status"] != "formal"], FIELDS)

    gallery_rows = []
    for r in read_csv(GALLERY_TRAIN):
        gallery_rows.append({
            "sample_id": r["sample_id"], "ear_id": r["ear_id"], "track_id": r["track_id"],
            "frame_idx": r["frame_idx"], "label": r["label"], "split": r["split"],
            "image_path": r["image_path"], "high_quality": r["high_quality"],
        })
    write_csv(OUT / "gallery_manifest.csv", gallery_rows,
              ["sample_id", "ear_id", "track_id", "frame_idx", "label", "split",
               "image_path", "high_quality"])

    summary = {
        "generated": datetime.now().astimezone().isoformat(timespec="seconds"),
        "stride": STRIDE,
        "identity_evidence": identity_ok,
        "gallery_identities": sorted(gallery_ids),
        "formal_by_ear": dict(Counter(r["ear_id"] for r in formal)),
        "formal_total": len(formal),
        "uncertain_total": len(rows) - len(formal),
        "missing_925_identities_in_926": sorted(set(gallery_ids) - set(identity_ok)),
    }
    (OUT / "build_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
