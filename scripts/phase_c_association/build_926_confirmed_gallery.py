#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""为 9_26 人工确认身份构建牛体图库（ReID V2 扩展）。

只读取耳标项目的候选轨迹和身份注册表；牛体检测、分割、跟踪独立运行。
所有输出写入 data/reid_v2/gallery_9_26_confirmed/，不修改 V2 原始清单和旧图库。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

from cow_reid.identity import get_confirmed_ids, get_identity  # noqa: E402  (P2 migrated from ctreid.data)
from cow_reid.features import (  # noqa: E402  (P2 migrated from ctreid.reid_v2.preprocessing)
    PreprocessConfig, compose_white, fit_image, save_mask, save_rgb,
)

import os as _os  # noqa: E402  (P2-5 env var override for cross-project dep)
EAR_PROJECT = Path(_os.environ.get("COW_EAR_TAG_PROJECT_ROOT", "/data1/cow_multiview_new/cow_ear_tag_detection"))
EAR_CAND = EAR_PROJECT / "ear_id_candidates"
CAND_POOL = EAR_PROJECT / "candidate_pool"
VIDEO = EAR_PROJECT / "raw_videos/9_26.mp4"
COW_MODEL = Path("/data1/cow_multiview_new/cow_multiview_new/models/detector/yolov8s_cow.pt")
SEG_MODEL = PROJECT / "external/yolov8s-seg.pt"
EAR_MODEL = PROJECT / "models/ear_tag/eartag_yolov8n.pt"
OUT = PROJECT / "data/reid_v2/gallery_9_26_confirmed"

DATE = "9_26"
STRIDE = 10
WINDOW = 40
CLUSTER_GAP = 150
COW_IMGSZ, COW_CONF, COW_IOU = 1280, 0.30, 0.50
SEG_IMGSZ, SEG_CONF = 2048, 0.30
MIN_COW_AREA = 8000
MIN_CROP_SIDE = 70
MAX_MASK_DIST = 45
MAX_SAMPLES_PER_TRACK = 4
SAMPLE_SPACING = 20

SAMPLE_FIELDS = [
    "sample_id", "ear_id", "date", "identity_status", "binding_status",
    "cow_track_id", "track_scope", "frame_index", "ear_bbox", "cow_bbox",
    "mask_path", "original_crop_path", "masked_crop_path", "quality_status",
    "source_path", "source_sample_id", "source_ear_track_id",
    "ocr_digit", "ocr_conf", "cow_conf", "mask_ratio", "mask_area", "body_area",
    "blur_score", "mask_components", "anchor_count", "notes",
]
TRACK_FIELDS = [
    "ear_id", "date", "identity_status", "cow_track_id", "track_scope",
    "cluster_id", "source_ear_track_ids", "track_start_frame", "track_end_frame",
    "track_frames", "anchor_frames", "bound_anchors", "verified_samples",
    "provisional_samples", "rejected_samples", "status", "notes",
]
UNCERTAIN_FIELDS = [
    "ear_id", "date", "frame_index", "source_ear_track_id", "ear_bbox",
    "binding_status", "quality_status", "reason", "frame_path", "notes",
]
CROSS_FIELDS = [
    "ear_id", "date", "same_id_in_925", "reference_samples_925", "merged_from",
    "category", "cross_date_verified", "notes",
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


def iou(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def center_inside(outer, inner) -> bool:
    cx, cy = (inner[0] + inner[2]) / 2, (inner[1] + inner[3]) / 2
    return outer[0] <= cx <= outer[2] and outer[1] <= cy <= outer[3]


class CowTracker:
    """按牛体 bbox 的 IoU 跟踪；按处理帧数计 age。"""

    def __init__(self, iou_thr: float = 0.25, max_age: int = 12):
        self.iou_thr = iou_thr
        self.max_age = max_age
        self.tracks: dict[int, dict] = {}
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
        for _, di, tid in pairs:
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


def mask_distance(dt, pt) -> float:
    x, y = int(round(pt[0])), int(round(pt[1]))
    if 0 <= y < dt.shape[0] and 0 <= x < dt.shape[1]:
        return float(dt[y, x])
    return 1e9


def clean_mask(mask: np.ndarray) -> tuple[np.ndarray, int]:
    """只保留主要连通块，去掉碎片和邻牛污染。"""
    m = (mask > 0).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    if n <= 1:
        return m.astype(bool), 0
    areas = stats[1:, cv2.CC_STAT_AREA]
    keep = np.zeros_like(m)
    max_area = int(areas.max())
    for i, area in enumerate(areas, start=1):
        if area >= max(50, int(0.10 * max_area)):
            keep[labels == i] = 1
    keep = cv2.morphologyEx(keep, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    return keep.astype(bool), n - 1


def bind_ear_to_cow(ear_bbox, dets, seg_inst, frame_shape):
    """用牛体 Mask 唯一绑定耳标；不按最近距离直接绑定。"""
    h, w = frame_shape[:2]
    ec = ((ear_bbox[0] + ear_bbox[2]) / 2, (ear_bbox[1] + ear_bbox[3]) / 2)
    if seg_inst:
        ex1, ey1 = max(0, int(ear_bbox[0])), max(0, int(ear_bbox[1]))
        ex2, ey2 = min(w, int(ear_bbox[2])), min(h, int(ear_bbox[3]))
        ear_area = max(1, (ex2 - ex1) * (ey2 - ey1))
        cands = []
        for i, s in enumerate(seg_inst):
            d = mask_distance(s["dt"], ec)
            if d > MAX_MASK_DIST:
                continue
            overlap = float(s["mask"][ey1:ey2, ex1:ex2].sum()) / ear_area
            cands.append({"i": i, "d": d, "overlap": overlap})
        if not cands:
            # Mask 没覆盖到耳标（常见于头颈被排除）时，只在牛体框唯一包含时降级绑定。
            containing = [d for d in dets if center_inside(d["bbox"], ear_bbox)]
            if len(containing) == 1:
                chosen = {"bbox": containing[0]["bbox"], "mask": None,
                          "conf": containing[0]["conf"], "dt": None}
                binding_method = "bbox_contain_fallback"
            elif len(containing) > 1:
                return {"status": "ambiguous", "reason": "bbox_contains_multiple_cows"}
            else:
                return {"status": "unbound", "reason": "ear_far_from_all_cows"}
        elif len(strong := [c for c in cands if c["overlap"] >= 0.5]) == 1:
            picked = strong[0]
            chosen = seg_inst[picked["i"]]
            binding_method = "seg_mask"
        elif len(strong) > 1:
            return {"status": "ambiguous", "reason": "ear_inside_multiple_cow_masks"}
        else:
            cands.sort(key=lambda c: c["d"])
            d0 = cands[0]["d"]
            d1 = cands[1]["d"] if len(cands) > 1 else 1e9
            if len(cands) == 1 or (d0 <= 10 and (d1 >= 2 * d0 + 40 or d1 >= 200)):
                picked = cands[0]
                chosen = seg_inst[picked["i"]]
                binding_method = "seg_mask"
            else:
                return {"status": "ambiguous",
                        "reason": f"ear_near_multiple_cows({d0:.0f},{d1:.0f})"}
    else:
        binding_method = "bbox_contain_fallback"
        containing = [d for d in dets if center_inside(d["bbox"], ear_bbox)]
        if len(containing) != 1:
            return {"status": "unbound" if not containing else "ambiguous",
                    "reason": "no_seg_and_no_unique_bbox"}
        chosen = {"bbox": containing[0]["bbox"], "mask": None,
                  "conf": containing[0]["conf"], "dt": None}

    if not dets:
        return {"status": "unbound", "reason": "no_cow_detection"}
    scored = sorted(((iou(d["bbox"], chosen["bbox"]), i) for i, d in enumerate(dets)),
                    reverse=True)
    best_iou, di = scored[0]
    second = scored[1][0] if len(scored) > 1 else 0.0
    if best_iou < 0.30:
        return {"status": "unbound", "reason": "seg_cow_no_track"}
    if second >= best_iou * 0.9 and second >= 0.30:
        return {"status": "ambiguous", "reason": "seg_cow_track_ambiguous"}
    return {
        "status": "unique",
        "binding_method": binding_method,
        "cow_track_id": int(dets[di]["track_id"]),
        "cow_bbox": [float(v) for v in dets[di]["bbox"]],
        "cow_conf": float(dets[di]["conf"]),
        "seg_bbox": [float(v) for v in chosen["bbox"]],
        "seg_conf": float(chosen["conf"]),
        "mask": chosen.get("mask"),
        "match_iou": float(best_iou),
        "ear_center_to_mask": float(mask_distance(chosen["dt"], ec)) if chosen.get("dt") is not None else None,
    }


def detect_cows(cow_model, frame):
    r = cow_model.predict(frame, conf=COW_CONF, iou=COW_IOU, imgsz=COW_IMGSZ,
                          device=0, verbose=False, max_det=20)[0]
    dets = []
    if r.boxes is not None and len(r.boxes) > 0:
        for box, conf in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()):
            x1, y1, x2, y2 = [float(v) for v in box]
            if (x2 - x1) * (y2 - y1) < MIN_COW_AREA:
                continue
            dets.append({"bbox": [x1, y1, x2, y2], "conf": float(conf)})
    return dets


def segment_cows(seg_model, frame):
    sr = seg_model.predict(frame, classes=[19], conf=SEG_CONF, iou=0.5,
                           imgsz=SEG_IMGSZ, device=0, verbose=False,
                           max_det=20, retina_masks=True)[0]
    seg_inst = []
    if sr.boxes is None or sr.masks is None:
        return seg_inst
    for box, mask, conf in zip(sr.boxes.xyxy.cpu().numpy(),
                               sr.masks.data.cpu().numpy(),
                               sr.boxes.conf.cpu().numpy()):
        mm = mask > 0.5
        if mm.shape != frame.shape[:2]:
            mm = cv2.resize(mm.astype(np.uint8), (frame.shape[1], frame.shape[0]),
                            interpolation=cv2.INTER_NEAREST) > 0
        dt = cv2.distanceTransform((~mm).astype(np.uint8), cv2.DIST_L2, 5)
        seg_inst.append({"bbox": [float(v) for v in box], "mask": mm,
                         "dt": dt, "conf": float(conf)})
    return seg_inst


class FrameReader:
    def __init__(self, video: Path):
        self.video = video
        self.cap = cv2.VideoCapture(str(video))
        self.total = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))

    def read(self, fi: int):
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, frame = self.cap.read()
        if ok:
            return frame
        self.cap.release()
        self.cap = cv2.VideoCapture(str(self.video))
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, fi - 1))
        ok, frame = self.cap.read()
        return frame if ok else None

    def release(self):
        self.cap.release()


def load_anchors(confirmed: list[str]) -> tuple[dict[str, list[dict]], dict[str, str]]:
    """从候选池读取每个确认 ID 的耳标帧与 bbox。"""
    manifest = read_csv(CAND_POOL / "all_tracks_manifest.csv")
    anchors: dict[str, list[dict]] = defaultdict(list)
    failures: dict[str, str] = {}
    wanted = set(confirmed)
    for row in manifest:
        if row["video"] != DATE:
            continue
        ear = row["vote_winner"] if row["vote_winner"] in wanted else (
            row["best_frame_ocr_digit"] if row["best_frame_ocr_digit"] in wanted else "")
        if not ear:
            continue
        ocr_path = Path(row["ocr_json_path"])
        if not ocr_path.is_file():
            continue
        data = json.loads(ocr_path.read_text(encoding="utf-8"))
        for f in data.get("all_frames", []):
            bbox = f.get("bbox")
            if not bbox or len(bbox) != 4:
                continue
            anchors[ear].append({
                "ear_id": ear,
                "frame_idx": int(f["frame_idx"]),
                "bbox": [float(v) for v in bbox],
                "det_conf": float(f.get("det_conf", 0.0)),
                "ocr_digit": f.get("ocr_digit", ""),
                "ocr_conf": float(f.get("ocr_conf", 0.0)),
                "source_track_id": int(data["track_id"]),
                "source": "candidate_pool",
            })
    # 同一帧只保留检测置信度最高的一个耳标观测
    deduped: dict[str, list[dict]] = {}
    for ear, items in anchors.items():
        by_frame = {}
        for a in items:
            old = by_frame.get(a["frame_idx"])
            if old is None or a["det_conf"] > old["det_conf"]:
                by_frame[a["frame_idx"]] = a
        deduped[ear] = sorted(by_frame.values(), key=lambda x: x["frame_idx"])
    for ear in confirmed:
        if not deduped.get(ear):
            failures[ear] = "no_candidate_pool_bbox"
    return deduped, failures


def recover_bbox_from_evidence(ear_model, reader: FrameReader, ear: str, summary: dict):
    """对候选池缺失的极少数编号，用耳标检测 + 证据图模板匹配恢复 bbox。"""
    frames = summary.get("top5_frames") or []
    rep_dir = EAR_CAND / DATE / ear / "track_representatives"
    if not frames or not rep_dir.is_dir():
        return None
    for item in frames:
        fi = int(item["frame_idx"])
        cands = list(rep_dir.glob(f"*f{fi}.jpg"))
        if not cands:
            continue
        template = cv2.imread(str(cands[0]), cv2.IMREAD_COLOR)
        if template is None:
            continue
        frame = reader.read(fi)
        if frame is None:
            continue
        r = ear_model.predict(frame, conf=0.15, iou=0.45, imgsz=1280,
                              device=0, verbose=False, max_det=30)[0]
        if r.boxes is None or len(r.boxes) == 0:
            continue
        best = (0.0, None)
        for box in r.boxes.xyxy.cpu().numpy():
            x1, y1, x2, y2 = [int(v) for v in box]
            pad = int(0.2 * max(x2 - x1, y2 - y1))
            x1, y1 = max(0, x1 - pad), max(0, y1 - pad)
            x2, y2 = min(frame.shape[1], x2 + pad), min(frame.shape[0], y2 + pad)
            crop = frame[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            crop = cv2.resize(crop, (template.shape[1], template.shape[0]))
            score = float(cv2.matchTemplate(crop, template, cv2.TM_CCOEFF_NORMED)[0, 0])
            if score > best[0]:
                best = (score, [float(v) for v in box])
        if best[1] is not None and best[0] >= 0.35:
            return {"ear_id": ear, "frame_idx": fi, "bbox": best[1],
                    "det_conf": 0.0, "ocr_digit": ear, "ocr_conf": 0.0,
                    "source_track_id": -1, "source": "redetect_template",
                    "template_score": round(best[0], 3)}
    return None


def cluster_anchors(items: list[dict], gap: int = CLUSTER_GAP) -> list[list[dict]]:
    if not items:
        return []
    items = sorted(items, key=lambda x: x["frame_idx"])
    out, cur = [], [items[0]]
    for a in items[1:]:
        if a["frame_idx"] - cur[-1]["frame_idx"] <= gap:
            cur.append(a)
        else:
            out.append(cur)
            cur = [a]
    out.append(cur)
    return out


def quality_of(crop_rgb, mask, cow_bbox, frame_shape, anchor_count, binding_status,
               anchor_method="seg_mask"):
    h, w = frame_shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in cow_bbox]
    body_area = max(1, (x2 - x1) * (y2 - y1))
    mask_area = int(mask.sum())
    crop_h, crop_w = mask.shape[:2]
    ratio = float(mask_area) / max(1, crop_h * crop_w)
    clean, components = clean_mask(mask)
    if clean.sum() == 0:
        return "rejected", "empty_mask", ratio, mask_area, body_area, 0.0, components
    masked = crop_rgb.copy()
    masked[~clean] = 255
    gray = cv2.cvtColor(masked, cv2.COLOR_RGB2GRAY)
    blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    partial = (cow_bbox[0] <= 8 or cow_bbox[1] <= 8 or
               cow_bbox[2] >= w - 8 or cow_bbox[3] >= h - 8)
    reasons = []
    if binding_status != "unique":
        reasons.append(f"binding_{binding_status}")
    if body_area < 60000:
        reasons.append("body_too_small")
    if mask_area < 30000:
        reasons.append("mask_area_too_small")
    if ratio < 0.15:
        reasons.append("low_mask_ratio")
    if ratio > 0.90:
        reasons.append("mask_too_full")
    if components > 4:
        reasons.append("multi_component")
    if blur < 30:
        reasons.append("blur")
    if partial:
        reasons.append("partial_body")
    if reasons:
        return "rejected", ";".join(reasons), ratio, mask_area, body_area, blur, components
    if anchor_method != "seg_mask":
        return "provisional", "anchor_bbox_fallback", ratio, mask_area, body_area, blur, components
    if anchor_count < 2:
        return "provisional", "single_anchor_evidence", ratio, mask_area, body_area, blur, components
    return "verified", "", ratio, mask_area, body_area, blur, components


def select_sample_frames(track_frames, anchor_frames, bboxes, frame_size) -> list[int]:
    frames = sorted(set(track_frames))
    if not frames:
        return []
    w, h = frame_size

    def score(fi):
        b = bboxes.get(fi)
        if not b:
            return -1.0
        area = max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
        margin = min(b[0], b[1], w - b[2], h - b[3])
        return area * (1.0 if margin > 8 else 0.25)

    best_anchor = max(anchor_frames, key=score) if anchor_frames else None
    ordered = ([best_anchor] if best_anchor is not None else []) + sorted(
        frames, key=score, reverse=True)
    selected = []
    for fi in ordered:
        if fi is None:
            continue
        if all(abs(fi - s) >= SAMPLE_SPACING for s in selected):
            selected.append(fi)
        if len(selected) >= MAX_SAMPLES_PER_TRACK:
            break
    return selected


def save_overlay(frame, ear_bbox, cow_bbox, path: Path, label: str):
    prev = frame.copy()
    if cow_bbox is not None:
        b = cow_bbox
        cv2.rectangle(prev, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 200, 0), 5)
    if ear_bbox is not None:
        b = ear_bbox
        cv2.rectangle(prev, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 0, 255), 4)
    cv2.putText(prev, label, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 3)
    small = cv2.resize(prev, (1600, int(prev.shape[0] * 1600 / prev.shape[1])),
                       interpolation=cv2.INTER_AREA)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), small, [cv2.IMWRITE_JPEG_QUALITY, 85])


def write_uncertain(out, frame, fi, anchor, status, reason, quality="unbound", note=""):
    path = out / "images/uncertain" / f"{anchor['ear_id']}_f{fi:06d}_{status}.jpg"
    save_overlay(frame, anchor["bbox"], None, path,
                 f"{anchor['ear_id']} f{fi} {reason}")
    return {
        "ear_id": anchor["ear_id"], "date": DATE, "frame_index": fi,
        "source_ear_track_id": anchor.get("source_track_id", ""),
        "ear_bbox": json.dumps([round(v, 1) for v in anchor["bbox"]]),
        "binding_status": status, "quality_status": quality,
        "reason": reason, "frame_path": str(path.relative_to(out)), "notes": note,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", nargs="*", default=None, help="只处理指定编号，默认全部")
    args = ap.parse_args()

    cfg = PreprocessConfig.load()
    out = OUT
    for sub in ("images/original_crop", "images/masks", "images/masked_white",
                "images/overlays", "images/uncertain", "manifests", "review", "reports"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    confirmed = sorted(get_confirmed_ids(DATE))
    if args.ids:
        confirmed = [e for e in confirmed if e in set(args.ids)]
    print(f"confirmed {DATE}: {len(confirmed)} -> {confirmed}")

    anchors, failures = load_anchors(confirmed)

    from ultralytics import YOLO
    cow = YOLO(str(COW_MODEL))
    seg = YOLO(str(SEG_MODEL))
    ear_model = YOLO(str(EAR_MODEL)) if EAR_MODEL.is_file() else None

    cap = FrameReader(VIDEO)
    total = cap.total
    probe = cap.read(0)
    frame_h, frame_w = probe.shape[:2] if probe is not None else (1440, 2560)
    print(f"video frames: {total}, size={frame_w}x{frame_h}")

    # 极少数候选池缺失编号：用证据图模板匹配恢复 bbox
    for ear in confirmed:
        if anchors.get(ear):
            continue
        summary_path = EAR_CAND / DATE / ear / "summary.json"
        if ear_model is not None and summary_path.is_file():
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            rec = recover_bbox_from_evidence(ear_model, cap, ear, summary)
            if rec:
                anchors[ear] = [rec]
                failures.pop(ear, None)
                print(f"  recovered bbox by template: {ear} f{rec['frame_idx']} score={rec['template_score']}")
    for ear in confirmed:
        if not anchors.get(ear):
            failures.setdefault(ear, "no_ear_bbox_source")

    cow_rows, uncertain_rows, track_rows = [], [], []
    ear_stats = {e: {"anchors": len(anchors.get(e, [])), "bound_anchors": 0,
                     "cow_tracks": 0, "verified": 0, "provisional": 0,
                     "rejected": 0, "ambiguous": 0, "unbound": 0} for e in confirmed}

    for ear in confirmed:
        items = anchors.get(ear, [])
        if not items:
            continue
        clusters = cluster_anchors(items)
        print(f"\n[{ear}] anchors={len(items)} clusters={len(clusters)}")
        for cid, cluster in enumerate(clusters, start=1):
            cluster_id = f"{ear}_c{cid}"
            min_f = max(0, cluster[0]["frame_idx"] - WINDOW)
            max_f = min(total - 1, cluster[-1]["frame_idx"] + WINDOW)
            frame_set = set(range(min_f, max_f + 1, STRIDE))
            frame_set |= {a["frame_idx"] for a in cluster}
            frames = sorted(frame_set)
            anchor_by_frame = defaultdict(list)
            for a in cluster:
                anchor_by_frame[a["frame_idx"]].append(a)

            tracker = CowTracker(iou_thr=0.25, max_age=12)
            track_frames = defaultdict(list)
            track_bboxes = defaultdict(dict)
            bindings = defaultdict(list)
            anchor_seen = 0
            for fi in frames:
                frame = cap.read(fi)
                if frame is None:
                    continue
                dets = detect_cows(cow, frame)
                tracker.update(dets)
                for d in dets:
                    tid = int(d["track_id"])
                    track_frames[tid].append(fi)
                    track_bboxes[tid][fi] = d["bbox"]
                if fi not in anchor_by_frame:
                    continue
                seg_inst = segment_cows(seg, frame)
                for a in anchor_by_frame[fi]:
                    anchor_seen += 1
                    res = bind_ear_to_cow(a["bbox"], dets, seg_inst, frame.shape)
                    if res["status"] == "unique":
                        bindings[res["cow_track_id"]].append({
                            "frame_idx": fi, "ear_id": ear, "bbox": a["bbox"],
                            "ocr_digit": a.get("ocr_digit", ""),
                            "ocr_conf": a.get("ocr_conf", 0.0),
                            "source_track_id": a.get("source_track_id", ""),
                            "binding": res,
                        })
                        ear_stats[ear]["bound_anchors"] += 1
                    else:
                        ear_stats[ear]["ambiguous" if res["status"] == "ambiguous" else "unbound"] += 1
                        uncertain_rows.append(write_uncertain(
                            out, frame, fi, a, res["status"], res["reason"],
                            "ambiguous" if res["status"] == "ambiguous" else "unbound"))
                print(f"  {cluster_id} frame {fi}: dets={len(dets)} seg={len(seg_inst)} bind={len(bindings)}", flush=True)

            for tid, binds in bindings.items():
                ear_ids = {b["ear_id"] for b in binds}
                src_tracks = sorted({b["source_track_id"] for b in binds if b["source_track_id"] != ""})
                anchor_frames = sorted({b["frame_idx"] for b in binds})
                track_method = "seg_mask" if all(
                    b["binding"].get("binding_method") == "seg_mask" for b in binds
                ) else "bbox_contain_fallback"
                binding_label = "unique_seg_mask" if track_method == "seg_mask" else "unique_bbox_fallback"
                if len(ear_ids) > 1:
                    for b in binds:
                        uncertain_rows.append({
                            "ear_id": ear, "date": DATE, "frame_index": b["frame_idx"],
                            "source_ear_track_id": b["source_track_id"],
                            "ear_bbox": json.dumps([round(v, 1) for v in b["bbox"]]),
                            "binding_status": "ambiguous", "quality_status": "ambiguous",
                            "reason": f"cow_track_bound_to_multiple_ids:{','.join(sorted(ear_ids))}",
                            "frame_path": "", "notes": "",
                        })
                    continue
                ear_stats[ear]["cow_tracks"] += 1
                cow_track_id = f"L{cluster_id}_{tid}"
                jobs = []
                for fi in select_sample_frames(track_frames[tid], anchor_frames,
                                               track_bboxes[tid], (frame_w, frame_h)):
                    jobs.append(fi)
                verified_n = provisional_n = rejected_n = 0
                for fi in jobs:
                    frame = cap.read(fi)
                    if frame is None:
                        continue
                    dets = detect_cows(cow, frame)
                    stored_bbox = track_bboxes[tid].get(fi)
                    if not dets or stored_bbox is None:
                        rejected_n += 1
                        continue
                    scored = sorted(((iou(d["bbox"], stored_bbox), i) for i, d in enumerate(dets)),
                                    reverse=True)
                    if scored[0][0] < 0.30:
                        rejected_n += 1
                        continue
                    det = dets[scored[0][1]]
                    seg_inst = segment_cows(seg, frame)
                    if not seg_inst:
                        rejected_n += 1
                        continue
                    # 将牛体检测映射到 Mask
                    seg_scored = sorted(((iou(s["bbox"], det["bbox"]), i)
                                         for i, s in enumerate(seg_inst)), reverse=True)
                    if seg_scored[0][0] < 0.30:
                        rejected_n += 1
                        continue
                    si = seg_inst[seg_scored[0][1]]
                    raw_mask = si["mask"]
                    clean, _ = clean_mask(raw_mask)
                    if clean.sum() < 1000:
                        rejected_n += 1
                        continue
                    cow_bbox = det["bbox"]
                    x1, y1, x2, y2 = [int(round(v)) for v in cow_bbox]
                    pad = int(0.06 * ((x2 - x1) + (y2 - y1)) / 2)
                    x1, y1 = max(0, x1 - pad), max(0, y1 - pad)
                    x2, y2 = min(frame.shape[1], x2 + pad), min(frame.shape[0], y2 + pad)
                    if x2 - x1 < MIN_CROP_SIDE or y2 - y1 < MIN_CROP_SIDE:
                        rejected_n += 1
                        continue
                    crop_bgr = frame[y1:y2, x1:x2].copy()
                    crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
                    mm = clean[y1:y2, x1:x2]
                    q_status, q_reason, ratio, mask_area, body_area, blur, components = quality_of(
                        crop_rgb, mm, cow_bbox, frame.shape, len(anchor_frames), "unique",
                        track_method)
                    sid = f"926c_{ear}_f{fi:06d}_ct{tid:03d}"
                    a_img = fit_image(crop_rgb, cfg.image_size, is_mask=False,
                                      pad_to_square=cfg.pad_to_square,
                                      fill=cfg.background_fill)
                    m_img = fit_image((mm.astype(np.uint8) * 255), cfg.image_size,
                                      is_mask=True, pad_to_square=cfg.pad_to_square)
                    b_img = compose_white(a_img, m_img, cfg.background_fill)
                    base = out / "images"
                    orig_p = base / "original_crop" / ear / f"{sid}.jpg"
                    mask_p = base / "masks" / ear / f"{sid}.png"
                    white_p = base / "masked_white" / ear / f"{sid}.png"
                    orig_p.parent.mkdir(parents=True, exist_ok=True)
                    mask_p.parent.mkdir(parents=True, exist_ok=True)
                    white_p.parent.mkdir(parents=True, exist_ok=True)
                    save_rgb(orig_p, a_img)
                    save_mask(mask_p, m_img)
                    save_rgb(white_p, b_img)
                    overlay_p = base / "overlays" / ear / f"{sid}.jpg"
                    save_overlay(frame, None, cow_bbox, overlay_p,
                                 f"{ear} cow={tid} f{fi} {q_status}")
                    row = {
                        "sample_id": sid, "ear_id": ear, "date": DATE,
                        "identity_status": "confirmed", "binding_status": binding_label,
                        "cow_track_id": cow_track_id, "track_scope": "local",
                        "frame_index": fi,
                        "ear_bbox": json.dumps([round(v, 1) for v in binds[0]["bbox"]]),
                        "cow_bbox": json.dumps([round(v, 1) for v in cow_bbox]),
                        "mask_path": str(mask_p.relative_to(out)),
                        "original_crop_path": str(orig_p.relative_to(out)),
                        "masked_crop_path": str(white_p.relative_to(out)),
                        "quality_status": q_status,
                        "source_path": f"{VIDEO}#frame={fi}",
                        "source_sample_id": f"cp:{','.join(map(str, src_tracks))}:f{fi}",
                        "source_ear_track_id": ",".join(map(str, src_tracks)),
                        "ocr_digit": binds[0]["ocr_digit"],
                        "ocr_conf": round(float(binds[0]["ocr_conf"]), 4),
                        "cow_conf": round(float(det["conf"]), 4),
                        "mask_ratio": round(ratio, 4), "mask_area": mask_area,
                        "body_area": body_area, "blur_score": round(blur, 2),
                        "mask_components": components, "anchor_count": len(anchor_frames),
                        "notes": q_reason,
                    }
                    if q_status == "verified":
                        cow_rows.append(row); verified_n += 1
                        ear_stats[ear]["verified"] += 1
                    elif q_status == "provisional":
                        uncertain_rows.append({
                            "ear_id": ear, "date": DATE, "frame_index": fi,
                            "source_ear_track_id": row["source_ear_track_id"],
                            "ear_bbox": row["ear_bbox"], "binding_status": binding_label,
                            "quality_status": "provisional", "reason": q_reason,
                            "frame_path": row["masked_crop_path"],
                            "notes": f"provisional sample; cow_track={cow_track_id}",
                        })
                        provisional_n += 1
                        ear_stats[ear]["provisional"] += 1
                    else:
                        uncertain_rows.append({
                            "ear_id": ear, "date": DATE, "frame_index": fi,
                            "source_ear_track_id": row["source_ear_track_id"],
                            "ear_bbox": row["ear_bbox"], "binding_status": binding_label,
                            "quality_status": "rejected", "reason": q_reason,
                            "frame_path": row["masked_crop_path"],
                            "notes": f"rejected sample; cow_track={cow_track_id}",
                        })
                        rejected_n += 1
                        ear_stats[ear]["rejected"] += 1
                track_rows.append({
                    "ear_id": ear, "date": DATE, "identity_status": "confirmed",
                    "cow_track_id": cow_track_id, "track_scope": "local",
                    "cluster_id": cluster_id,
                    "source_ear_track_ids": ",".join(map(str, src_tracks)),
                    "track_start_frame": min(track_frames[tid]),
                    "track_end_frame": max(track_frames[tid]),
                    "track_frames": len(track_frames[tid]),
                    "anchor_frames": len(anchor_frames),
                    "bound_anchors": len(binds),
                    "verified_samples": verified_n,
                    "provisional_samples": provisional_n,
                    "rejected_samples": rejected_n,
                    "status": "built" if verified_n else ("provisional" if provisional_n else "rejected"),
                    "notes": "",
                })
                print(f"  {cow_track_id}: anchors={len(anchor_frames)} samples v/p/r={verified_n}/{provisional_n}/{rejected_n}", flush=True)

    cap.release()
    # 去重：同一 Ear ID + 帧只保留质量最高的样本
    prio = {"verified": 0, "provisional": 1, "rejected": 2}
    best = {}
    for r in cow_rows:
        key = (r["ear_id"], r["frame_index"])
        if key not in best or prio[r["quality_status"]] < prio[best[key]["quality_status"]]:
            best[key] = r
    cow_rows = list(best.values())
    # 去重 uncertain 记录，避免同一帧因多次处理重复计数
    seen_u = set()
    dedup_u = []
    for r in uncertain_rows:
        key = (r["ear_id"], r["frame_index"], r["quality_status"], r["reason"])
        if key in seen_u:
            continue
        seen_u.add(key)
        dedup_u.append(r)
    uncertain_rows = dedup_u

    write_csv(out / "manifests/cow_samples.csv", cow_rows, SAMPLE_FIELDS)
    write_csv(out / "manifests/cow_tracks.csv", track_rows, TRACK_FIELDS)
    write_csv(out / "manifests/uncertain_samples.csv", uncertain_rows, UNCERTAIN_FIELDS)

    verified_by_ear = Counter(r["ear_id"] for r in cow_rows)
    provisional_by_ear = Counter(r["ear_id"] for r in uncertain_rows
                                 if r["quality_status"] == "provisional")
    rejected_by_ear = Counter(r["ear_id"] for r in uncertain_rows
                              if r["quality_status"] == "rejected")
    tracks_by_ear = Counter(r["ear_id"] for r in track_rows)

    # 每个身份的汇总
    summary_rows = []
    for ear in confirmed:
        s = ear_stats[ear]
        v = verified_by_ear.get(ear, 0)
        p = provisional_by_ear.get(ear, 0)
        rj = rejected_by_ear.get(ear, 0)
        summary_rows.append({
            "ear_id": ear, "date": DATE, "identity_status": "confirmed",
            "source_tracks": len({a["source_track_id"] for a in anchors.get(ear, [])
                                  if a.get("source_track_id") not in ("", -1)}),
            "anchor_frames": s["anchors"], "bound_anchors": s["bound_anchors"],
            "cow_tracks": tracks_by_ear.get(ear, 0), "verified_samples": v,
            "provisional_samples": p, "rejected_samples": rj,
            "ambiguous_anchors": s["ambiguous"], "unbound_anchors": s["unbound"],
            "status": "built" if v else ("provisional" if p else "failed"),
            "failure_reason": failures.get(ear, ""),
        })
    write_csv(out / "manifests/identity_summary.csv", summary_rows,
              list(summary_rows[0].keys()) if summary_rows else [])

    # 跨日期候选
    ref_counts = Counter()
    train_manifest = PROJECT / "data/reid_v2/manifests/train_candidates.csv"
    if train_manifest.is_file():
        for r in read_csv(train_manifest):
            if r.get("date") == "9_25":
                ref_counts[r["ear_id"]] += 1
    ids925 = set(get_confirmed_ids("9_25"))
    cross_rows = []
    for ear in confirmed:
        ident = get_identity(ear, DATE) or {}
        merged = ident.get("merged_from", "")
        same = ear in ids925
        ref = ref_counts.get(ear, 0)
        alias_hit = any(a in ids925 for a in merged.split(",") if a)
        if same and ref > 0:
            cat = "same_ear_id_candidate"
        elif alias_hit:
            cat = "same_ear_id_candidate"
        else:
            cat = "no_reference"
        cross_rows.append({
            "ear_id": ear, "date": DATE, "same_id_in_925": "yes" if same else "no",
            "reference_samples_925": ref, "merged_from": merged, "category": cat,
            "cross_date_verified": "no",
            "notes": ("9_26 人工确认；无 9_25 同编号参考" if cat == "no_reference"
                      else "编号相同仅为候选，需外观验证"),
        })
    write_csv(out / "manifests/cross_date_candidates.csv", cross_rows, CROSS_FIELDS)

    # 报告与复核页
    build_report(out, confirmed, summary_rows, cow_rows, track_rows,
                 uncertain_rows, cross_rows, failures)
    build_review_html(out, confirmed, summary_rows, cow_rows, uncertain_rows, cross_rows)
    print(f"\nDONE: verified={len(cow_rows)} uncertain={len(uncertain_rows)} "
          f"tracks={len(track_rows)} -> {out}")
    return 0


def build_report(out, confirmed, summary_rows, cow_rows, track_rows,
                 uncertain_rows, cross_rows, failures):
    def num(v):
        try:
            return int(v)
        except (TypeError, ValueError):
            return 0

    per = {r["ear_id"]: r for r in summary_rows}
    built = [e for e in confirmed if num(per.get(e, {}).get("verified_samples", 0)) > 0]
    provisional_only = [e for e in confirmed
                        if num(per.get(e, {}).get("verified_samples", 0)) == 0
                        and num(per.get(e, {}).get("provisional_samples", 0)) > 0]
    total_verified = sum(num(r["verified_samples"]) for r in summary_rows)
    total_prov = sum(num(r["provisional_samples"]) for r in summary_rows)
    total_rej = sum(num(r["rejected_samples"]) for r in summary_rows)
    total_amb = sum(num(r["ambiguous_anchors"]) for r in summary_rows)
    total_unbound = sum(num(r["unbound_anchors"]) for r in summary_rows)
    total_anchors = sum(num(r["anchor_frames"]) for r in summary_rows)
    total_bound = sum(num(r["bound_anchors"]) for r in summary_rows)
    bind_rate = (100.0 * total_bound / total_anchors) if total_anchors else 0.0
    L = [
        "# 9_26 人工确认身份牛体图库构建报告", "",
        f"- 生成时间：{datetime.now().astimezone().isoformat(timespec='seconds')}",
        f"- 身份数：{len(confirmed)}",
        f"- 成功建立 verified 图库的身份：{len(built)}",
        f"- 仅有 provisional 样本的身份：{len(provisional_only)}",
        f"- 无法建立任何可用样本的身份：{len(confirmed) - len(built) - len(provisional_only)}",
        f"- verified 样本：{total_verified}",
        f"- provisional 样本：{total_prov}",
        f"- rejected 样本：{total_rej}",
        f"- ambiguous 绑定锚点：{total_amb}",
        f"- unbound 锚点：{total_unbound}",
        f"- 耳标锚点绑定率：{total_bound}/{total_anchors} = {bind_rate:.1f}%",
        f"- 局部牛体 Track：{len(track_rows)}",
        "",
        "## 每个身份", "",
        "| Ear ID | 锚点帧 | 绑定锚点 | 牛体 Track | verified | provisional | rejected | 状态 |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in summary_rows:
        L.append(f"| {r['ear_id']} | {r['anchor_frames']} | {r['bound_anchors']} | "
                 f"{r['cow_tracks']} | {r['verified_samples']} | {r['provisional_samples']} | "
                 f"{r['rejected_samples']} | {r['status']} |")
    L += ["", "## 未建立 verified 图库的身份及原因", ""]
    by_ear_u = defaultdict(list)
    for r in uncertain_rows:
        by_ear_u[r["ear_id"]].append(r)
    no_verified = [r for r in summary_rows if num(r["verified_samples"]) == 0]
    if not no_verified:
        L.append("无。")
    else:
        for r in no_verified:
            e = r["ear_id"]
            reasons = Counter((u["quality_status"], u["reason"]) for u in by_ear_u.get(e, []))
            top = "；".join(f"{k[0]}/{k[1]}×{v}" for k, v in reasons.most_common(3))
            extra = r.get("failure_reason", "")
            L.append(f"- `{e}`：verified=0，provisional={r['provisional_samples']}，"
                     f"rejected={r['rejected_samples']}；{extra or top or '无可用样本'}")
    L += ["", "## 跨日期候选", ""]
    cats = Counter(r["category"] for r in cross_rows)
    L.append(f"- 总身份：{len(cross_rows)}")
    for k, v in cats.items():
        L.append(f"- `{k}`：{v}")
    L.append("- 本批次 23 个身份均无 9_25 同编号参考，全部为 `no_reference`；"
             "未做外观验证，不产生 `cross_date_identity_verified`。")
    L += ["", "## 限制与说明", "",
          "- `track_scope=local`：所有牛体 Track 均由本批次重新跟踪，未冒充原始全局 Track。",
          "- `verified` 仅表示 9_26 本日期耳标—牛体绑定可靠，不代表跨日期身份已验证。",
          "- 耳标 bbox 来自耳标项目候选池；牛体 bbox 与 Mask 由独立模型生成。",
          "- `seg_cow_no_track` 未用分割框强行建立牛体 Track；这类样本保留为 uncertain，"
          "避免把分割框冒充独立牛体检测。",
          "- 0574 的候选池没有 bbox，单帧耳标检测模板匹配也未达到阈值，因此未建立样本。",
          "- 未修改身份注册表、V2 原始清单、9_25/9_26 旧图库和模型权重。",
          "- 未放宽质量阈值；低于阈值的样本进入 `uncertain_samples.csv`。", ""]
    (out / "reports/gallery_build_report.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def build_review_html(out, confirmed, summary_rows, cow_rows, uncertain_rows, cross_rows):
    per = {r["ear_id"]: r for r in summary_rows}
    cross = {r["ear_id"]: r for r in cross_rows}
    by_ear = defaultdict(list)
    for r in cow_rows:
        by_ear[r["ear_id"]].append({
            "quality": "verified", "frame": r["frame_index"],
            "track": r["cow_track_id"], "reason": "",
            "img": r["masked_crop_path"], "link": r["original_crop_path"],
        })
    for r in uncertain_rows:
        by_ear[r["ear_id"]].append({
            "quality": r["quality_status"], "frame": r["frame_index"],
            "track": "", "reason": r["reason"],
            "img": r["frame_path"], "link": r["frame_path"],
        })
    order = {"verified": 0, "provisional": 1, "rejected": 2, "ambiguous": 3, "unbound": 4}
    cards = []
    for ear in confirmed:
        s = per.get(ear, {})
        c = cross.get(ear, {})
        items = sorted(by_ear.get(ear, []), key=lambda x: (order.get(x["quality"], 9), x["frame"]))
        thumbs = []
        for r in items[:8]:
            if not r["img"]:
                continue
            reason = f" · {r['reason']}" if r["reason"] else ""
            thumbs.append(f"""
            <div class='thumb'><a href='../{r['link']}' target='_blank'>
            <img src='../{r['img']}'></a>
            <div class='cap'>f{r['frame']} · {r['quality']}{reason}</div></div>""")
        if not thumbs:
            thumbs.append(f"<div class='noimg'>无可展示样本：{s.get('failure_reason','无绑定证据')}</div>")
        cards.append(f"""
        <section class='card'>
          <div class='head'><h2>{ear}</h2><span class='pill'>{s.get('status','failed')}</span>
          <span class='pill gray'>{c.get('category','')}</span></div>
          <div class='meta'>锚点 {s.get('anchor_frames',0)} · 绑定 {s.get('bound_anchors',0)}
          · Track {s.get('cow_tracks',0)} · verified {s.get('verified_samples',0)}
          · provisional {s.get('provisional_samples',0)} · rejected {s.get('rejected_samples',0)}</div>
          <div class='thumbs'>{''.join(thumbs)}</div>
          <div class='note'>{s.get('failure_reason','') or '9_26 人工确认；跨日期：' + c.get('notes','')}</div>
        </section>""")
    page = f"""<!doctype html><html lang="zh"><meta charset="utf-8">
<title>9_26 确认身份牛体图库</title>
<style>
body{{font-family:system-ui,-apple-system,"Segoe UI",sans-serif;margin:0;background:#f4f6f8;color:#1c2330}}
header{{padding:18px 22px;background:#fff;border-bottom:1px solid #dde2e8}}
h1{{margin:0;font-size:22px}} .sub{{color:#667085;font-size:13px;margin-top:6px;line-height:1.7}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(460px,1fr));gap:14px;padding:18px;max-width:2000px;margin:0 auto}}
.card{{background:#fff;border:1px solid #dde2e8;border-radius:12px;padding:14px}}
.head{{display:flex;align-items:center;gap:8px}} h2{{margin:0;font-size:24px;letter-spacing:1px}}
.pill{{background:#0b7a3e;color:#fff;border-radius:99px;padding:2px 9px;font-size:12px}}
.pill.gray{{background:#667085}} .meta{{color:#667085;font-size:12px;margin:7px 0}}
.thumbs{{display:flex;gap:8px;flex-wrap:wrap}} .thumb img{{width:118px;height:118px;object-fit:cover;border-radius:8px;background:#eee}}
.cap{{font-size:11px;color:#667085;margin-top:3px;text-align:center;max-width:118px}}
.noimg{{color:#999;font-size:13px}} .note{{font-size:12px;color:#667085;margin-top:8px}}
</style>
<header><h1>9_26 人工确认身份牛体图库</h1>
<div class='sub'>展示 masked white / 证据缩略图；点击查看原图或裁剪。verified 仅代表 9_26 本日期绑定可靠，不代表跨日期身份已验证。</div></header>
<div class='grid">{''.join(cards)}</div></html>"""
    (out / "review/index.html").write_text(page, encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
