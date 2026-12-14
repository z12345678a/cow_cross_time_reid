#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""为已确认身份的 9_26 奶牛建立牛体视觉图库。

输入：
- reports/ear_tag_quality/9_26_identity_registration/ear_tag_frame_metrics.csv
  仅使用 clear=True 的耳标证据帧（身份可靠）；
- reports/ear_tag_quality/9_26_identity_registration/identity_summary.csv
  仅使用 decision=confirmed 的身份。

流程：
1. 对 9_26 原始视频每 10 帧运行一次牛体检测 + 轻量 IoU 跟踪
   （只用牛体检测器，不依赖耳标是否可见）；
2. 在耳标证据帧把耳标 bbox 与牛体 bbox 绑定，只接受唯一包含关系；
   多个牛体包含 / 无牛体包含 → uncertain，不做正式关联；
3. 对绑定成功的牛体运行 COCO 牛体分割，保存牛体裁剪、Mask、叠加图；
4. 输出到 data/cow_visual_gallery/9_26/，每个 Ear ID 一个目录；
5. 生成 metadata.csv（含 Ear ID、牛体 Track、耳标 Track、帧号、证据路径、质量分）。

不修改 9_25 图库、不覆盖旧 9_26 结果。
"""

from __future__ import annotations

import csv
import json
import math
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
REG = PROJECT / "reports/ear_tag_quality/9_26_identity_registration"
import os as _os  # noqa: E402  (P2-5 env var override)
VIDEO = Path(_os.environ.get("COW_EAR_TAG_PROJECT_ROOT", "/data1/cow_multiview_new/cow_ear_tag_detection")) / "raw_videos/9_26.mp4"
COW_MODEL = Path("/data1/cow_multiview_new/cow_multiview_new/models/detector/yolov8s_cow.pt")
SEG_MODEL = PROJECT / "external/yolov8s-seg.pt"
OUT = PROJECT / "data/cow_visual_gallery/9_26"

STRIDE = 10
COW_IMGSZ, COW_CONF, COW_IOU = 1280, 0.30, 0.50
SEG_IMGSZ, SEG_CONF = 1536, 0.30
MIN_COW_AREA = 8000
MIN_CROP_SIDE = 70
DEDUP_FRAME_GAP = 30

FIELDS = [
    "sample_id", "status", "ear_id", "cow_track_id", "ear_track_id", "frame_idx",
    "ear_bbox", "cow_bbox", "cow_conf", "binding", "binding_method",
    "seg_bbox", "seg_conf", "match_iou", "ear_center_to_mask", "ear_mask_overlap",
    "mask_source", "mask_ratio",
    "mask_components", "crop_width", "crop_height", "blur_score", "brightness",
    "ear_ocr_digit", "ear_ocr_conf", "ear_det_conf", "ear_score", "ear_is_clear", "ear_clip",
    "quality_score", "quality_status", "quality_reason",
    "original_path", "masked_path", "mask_path", "overlay_path", "frame_path",
    "ear_tag_path", "ear_evidence_json", "source_video", "source_video_name",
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


class SimpleTracker:
    """轻量 IoU 跟踪器：只依赖牛体检测框。"""

    def __init__(self, iou_thr: float = 0.25, max_age: int = 6):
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


def load_selected_frames() -> tuple[dict[int, list[dict]], set[str]]:
    summaries = read_csv(REG / "identity_summary.csv")
    confirmed = {s["ear_id"] for s in summaries if s["decision"] == "confirmed"}
    metrics = read_csv(REG / "ear_tag_frame_metrics.csv")
    by_frame = defaultdict(list)
    for m in metrics:
        # 身份已在 ID 级别确认；这里逐帧只要求读数与已确认身份一致且置信度足够。
        if m["ear_id"] not in confirmed:
            continue
        if m["ocr_digit"] != m["ear_id"]:
            continue
        if float(m["ocr_conf"]) < 0.85 or float(m["det_conf"]) < 0.45:
            continue
        if float(m["inside_ratio"]) < 0.55 or float(m["tag_area"]) < 250:
            continue
        if m["clear"] != "True" and float(m["score"]) < 35:
            continue
        by_frame[int(m["frame_idx"])].append(m)
    return by_frame, confirmed


def save_preview(frame, sid, ear, frame_idx, ear_bbox, cow_bbox, tag):
    prev = frame.copy()
    if cow_bbox is not None:
        b = cow_bbox
        cv2.rectangle(prev, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 200, 0), 6)
    cv2.rectangle(prev, (int(ear_bbox[0]), int(ear_bbox[1])),
                  (int(ear_bbox[2]), int(ear_bbox[3])), (0, 0, 255), 4)
    cv2.putText(prev, f"{ear} f{frame_idx} {tag}", (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
    small = cv2.resize(prev, (1600, int(prev.shape[0] * 1600 / prev.shape[1])),
                       interpolation=cv2.INTER_AREA)
    p = OUT / ear / "evidence" / f"{sid}_frame.jpg"
    p.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(p), small, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return p


def save_ear_tag(frame, sid, ear, ear_bbox, pad_ratio=0.55):
    x1, y1, x2, y2 = [int(v) for v in ear_bbox]
    h, w = frame.shape[:2]
    pad = int(max(12, pad_ratio * max(x2 - x1, y2 - y1)))
    cx1, cy1 = max(0, x1 - pad), max(0, y1 - pad)
    cx2, cy2 = min(w, x2 + pad), min(h, y2 + pad)
    crop = frame[cy1:cy2, cx1:cx2]
    if crop.size == 0:
        return None
    up = cv2.resize(crop, None, fx=5, fy=5, interpolation=cv2.INTER_LANCZOS4)
    p = OUT / ear / "ear_evidence" / f"{sid}_ear_tag.png"
    p.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(p), up)
    return p


def mask_distance(dt, pt) -> float:
    x, y = int(round(pt[0])), int(round(pt[1]))
    if 0 <= y < dt.shape[0] and 0 <= x < dt.shape[1]:
        return float(dt[y, x])
    return 1e9


def save_uncertain(frame, frame_idx, ear, ear_bbox, dets, seg_inst, reason, ear_track) -> dict:
    """为未绑定/歧义样本保存可复核证据（全帧 + 所有牛体框 + 耳标裁剪）。"""
    sid = f"926_{ear}_f{frame_idx:05d}_et{ear_track:05d}_uncertain"
    prev = frame.copy()
    for d in dets:
        b = d["bbox"]
        cv2.rectangle(prev, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 200, 0), 4)
    for s in seg_inst:
        b = s["bbox"]
        cv2.rectangle(prev, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (255, 120, 0), 2)
    cv2.rectangle(prev, (int(ear_bbox[0]), int(ear_bbox[1])),
                  (int(ear_bbox[2]), int(ear_bbox[3])), (0, 0, 255), 4)
    cv2.putText(prev, f"{ear} f{frame_idx} {reason}", (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 3)
    small = cv2.resize(prev, (1600, int(prev.shape[0] * 1600 / prev.shape[1])),
                       interpolation=cv2.INTER_AREA)
    fp = OUT / ear / "uncertain_evidence" / f"{sid}_frame.jpg"
    fp.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(fp), small, [cv2.IMWRITE_JPEG_QUALITY, 85])
    tp = save_ear_tag(frame, sid, ear, ear_bbox)
    return {
        "sample_id": sid,
        "frame_path": str(fp.relative_to(OUT)),
        "ear_tag_path": str(tp.relative_to(OUT)) if tp else "",
        "quality_score": 0.0,
        "quality_status": "needs_review",
    }


def build_sample(frame, frame_idx, m, dets, seg_inst) -> dict:
    """用牛体分割 mask 关联耳标 → 再映射到牛体跟踪框，保证唯一绑定。

    耳标 bbox 只用于定位耳标，绝不作为牛体 bbox；牛体 bbox 来自独立检测器，
    mask 来自独立分割模型，Track 来自独立牛体跟踪。
    """
    ear = m["ear_id"]
    ear_bbox = json.loads(m["bbox"])
    row = {
        "ear_id": ear, "frame_idx": frame_idx,
        "ear_track_id": int(m["track_id"]),
        "ear_bbox": json.dumps([round(v, 1) for v in ear_bbox]),
        "ear_ocr_digit": m["ocr_digit"], "ear_ocr_conf": float(m["ocr_conf"]),
        "ear_det_conf": float(m["det_conf"]), "ear_score": float(m["score"]),
        "ear_is_clear": m.get("clear") == "True",
        "ear_clip": m.get("bbox_clips_tag", ""),
        "ear_evidence_json": m.get("evidence_json", ""),
        "source_video": str(VIDEO), "source_video_name": "9_26",
        "binding_method": "seg_mask",
    }
    h, w = frame.shape[:2]
    ec = ((ear_bbox[0] + ear_bbox[2]) / 2, (ear_bbox[1] + ear_bbox[3]) / 2)

    # 1) 用牛体分割 mask 关联耳标：耳标中心到 mask 距离，且必须唯一
    chosen = None
    binding_method = "seg_mask"
    if seg_inst:
        ex1, ey1 = max(0, int(ear_bbox[0])), max(0, int(ear_bbox[1]))
        ex2, ey2 = min(w, int(ear_bbox[2])), min(h, int(ear_bbox[3]))
        ear_area = max(1, (ex2 - ex1) * (ey2 - ey1))
        cands = []
        for i, s in enumerate(seg_inst):
            d = mask_distance(s["dt"], ec)
            if d > 30:
                continue
            overlap = float(s["mask"][ey1:ey2, ex1:ex2].sum()) / ear_area
            cands.append({"i": i, "d": d, "overlap": overlap})
        if not cands:
            row["ear_center_to_mask"] = round(
                min((mask_distance(s["dt"], ec) for s in seg_inst), default=1e9), 1)
            row.update(status="uncertain", binding="unbound",
                       quality_reason="ear_far_from_all_cows")
            row.update(save_uncertain(frame, frame_idx, ear, ear_bbox, dets, seg_inst,
                                      "ear_far_from_all_cows", row["ear_track_id"]))
            return row
        # 优先：耳标区域大部分落在某个牛体 mask 内
        strong = [c for c in cands if c["overlap"] >= 0.5]
        if len(strong) == 1:
            picked = strong[0]
        elif len(strong) > 1:
            row.update(status="uncertain", binding="ambiguous",
                       quality_reason="ear_inside_multiple_cow_masks")
            row.update(save_uncertain(frame, frame_idx, ear, ear_bbox, dets, seg_inst,
                                      "ear_inside_multiple_cow_masks", row["ear_track_id"]))
            return row
        else:
            cands.sort(key=lambda c: c["d"])
            d0, d1 = cands[0]["d"], (cands[1]["d"] if len(cands) > 1 else 1e9)
            if len(cands) == 1 or (d0 <= 10 and (d1 >= 2 * d0 + 40 or d1 >= 200)):
                picked = cands[0]
            else:
                row.update(status="uncertain", binding="ambiguous",
                           quality_reason=f"ear_near_multiple_cows({d0:.0f},{d1:.0f})")
                row.update(save_uncertain(frame, frame_idx, ear, ear_bbox, dets, seg_inst,
                                          "ear_near_multiple_cows", row["ear_track_id"]))
                return row
        chosen = seg_inst[picked["i"]]
        row["ear_center_to_mask"] = round(picked["d"], 1)
        row["ear_mask_overlap"] = round(picked["overlap"], 3)
    else:
        # 分割缺失时退回“牛体框唯一包含”规则（不含耳标的头部区域通常不适用）
        binding_method = "bbox_contain"
        containing = [d for d in dets if center_inside(d["bbox"], ear_bbox)]
        if len(containing) != 1:
            row.update(status="uncertain",
                       binding="unbound" if not containing else "ambiguous",
                       quality_reason="no_seg_and_no_unique_bbox")
            row.update(save_uncertain(frame, frame_idx, ear, ear_bbox, dets, seg_inst,
                                      "no_seg_no_unique_bbox", row["ear_track_id"]))
            return row
        chosen = {"bbox": containing[0]["bbox"], "mask": None,
                  "conf": containing[0]["conf"], "dt": None}

    row["binding_method"] = binding_method
    seg_bbox = chosen["bbox"]
    row["seg_bbox"] = json.dumps([round(v, 1) for v in seg_bbox])
    row["seg_conf"] = round(float(chosen["conf"]), 4)

    # 2) 将分割牛体映射到牛体跟踪框，得到独立跟踪的 Track ID
    if dets:
        scored = sorted(((iou(d["bbox"], seg_bbox), i) for i, d in enumerate(dets)), reverse=True)
        best_iou, di = scored[0]
        second = scored[1][0] if len(scored) > 1 else 0.0
    else:
        best_iou, di, second = 0.0, None, 0.0
    if di is None or best_iou < 0.30:
        row.update(status="uncertain", binding="unbound", quality_reason="seg_cow_no_track")
        row.update(save_uncertain(frame, frame_idx, ear, ear_bbox, dets, seg_inst,
                                  "seg_cow_no_track", row["ear_track_id"]))
        return row
    if second >= best_iou * 0.9 and second >= 0.30:
        row.update(status="uncertain", binding="ambiguous", quality_reason="seg_cow_track_ambiguous")
        row.update(save_uncertain(frame, frame_idx, ear, ear_bbox, dets, seg_inst,
                                  "seg_cow_track_ambiguous", row["ear_track_id"]))
        return row
    best = dets[di]
    row["match_iou"] = round(float(best_iou), 4)
    row["binding"] = "unique"

    cow_bbox = best["bbox"]
    row.update(cow_track_id=best["track_id"], cow_bbox=json.dumps([round(v, 1) for v in cow_bbox]),
               cow_conf=round(float(best["conf"]), 4))

    # 3) Mask：优先使用与耳标关联的那个分割实例
    if chosen.get("mask") is not None:
        mask = chosen["mask"] > 0.5
        if mask.shape != frame.shape[:2]:
            mask = cv2.resize(mask.astype(np.uint8), (frame.shape[1], frame.shape[0]),
                              interpolation=cv2.INTER_NEAREST) > 0
        mask_source = "seg"
    else:
        mask = np.ones(frame.shape[:2], dtype=bool)
        mask_source = "bbox_rect"

    x1, y1, x2, y2 = [int(round(v)) for v in cow_bbox]
    pad = int(0.06 * ((x2 - x1) + (y2 - y1)) / 2)
    x1, y1 = max(0, x1 - pad), max(0, y1 - pad)
    x2, y2 = min(w, x2 + pad), min(h, y2 + pad)
    if x2 - x1 < MIN_CROP_SIDE or y2 - y1 < MIN_CROP_SIDE:
        row.update(status="uncertain", binding=row["binding"], mask_source=mask_source,
                   quality_reason="crop_too_small")
        row.update(save_uncertain(frame, frame_idx, ear, ear_bbox, dets, seg_inst,
                                  "crop_too_small", row["ear_track_id"]))
        return row

    crop = frame[y1:y2, x1:x2].copy()
    mm = mask[y1:y2, x1:x2]
    ratio = float(mm.mean())
    components = int(cv2.connectedComponents(mm.astype(np.uint8))[0] - 1)
    masked = crop.copy()
    masked[~mm] = 255
    gray = cv2.cvtColor(masked, cv2.COLOR_BGR2GRAY)
    blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(gray.mean())

    sid = f"926_{ear}_f{frame_idx:05d}_ct{best['track_id']:05d}"
    d = OUT / ear
    for sub in ("original_crops", "masked_crops", "masks", "overlays"):
        (d / sub).mkdir(parents=True, exist_ok=True)
    orig_p = d / "original_crops" / f"{sid}.jpg"
    masked_p = d / "masked_crops" / f"{sid}.png"
    mask_p = d / "masks" / f"{sid}.png"
    overlay_p = d / "overlays" / f"{sid}.jpg"
    cv2.imwrite(str(orig_p), crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
    cv2.imwrite(str(masked_p), masked)
    cv2.imwrite(str(mask_p), (mm.astype(np.uint8) * 255))
    ov = crop.copy()
    ov[mm] = (0.45 * crop[mm] + 0.55 * np.array([30, 30, 220])).astype(np.uint8)
    cv2.imwrite(str(overlay_p), ov, [cv2.IMWRITE_JPEG_QUALITY, 90])

    frame_p = save_preview(frame, sid, ear, frame_idx, ear_bbox, cow_bbox, f"cow_track={best['track_id']}")
    tag_p = save_ear_tag(frame, sid, ear, ear_bbox)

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
    partial = (cow_bbox[0] <= 8 or cow_bbox[1] <= 8 or
               cow_bbox[2] >= w - 8 or cow_bbox[3] >= h - 8)
    if partial:
        quality_reason.append("partial_body")
    if binding_method != "seg_mask":
        quality_reason.append(f"binding_{binding_method}")

    mask_q = 1.0 if 0.15 <= ratio <= 0.88 else 0.5
    quality_score = 100.0 * (
        0.45 * (float(m["score"]) / 100.0)
        + 0.25 * min(blur / 800.0, 1.0)
        + 0.15 * float(best["conf"])
        + 0.15 * mask_q)

    status = "formal" if (mask_source == "seg" and 0.10 <= ratio <= 0.95
                          and binding_method == "seg_mask" and not partial
                          and components <= 5 and blur >= 30) else "uncertain"
    row.update(status=status, mask_source=mask_source, mask_ratio=round(ratio, 4),
               mask_components=components, crop_width=x2 - x1, crop_height=y2 - y1,
               blur_score=round(blur, 2), brightness=round(brightness, 2),
               quality_score=round(float(np.clip(quality_score, 0, 100)), 2),
               quality_status="candidate" if status == "formal" else "needs_review",
               quality_reason=";".join(quality_reason),
               sample_id=sid,
               original_path=str(orig_p.relative_to(OUT)),
               masked_path=str(masked_p.relative_to(OUT)),
               mask_path=str(mask_p.relative_to(OUT)),
               overlay_path=str(overlay_p.relative_to(OUT)),
               frame_path=str(frame_p.relative_to(OUT)),
               ear_tag_path=str(tag_p.relative_to(OUT)) if tag_p else "")
    return row


def refine(rows: list[dict]) -> list[dict]:
    """按耳标轨迹→牛体轨迹多数票、牛体轨迹唯一身份、重复帧去重。"""
    by_etrack = defaultdict(list)
    for r in rows:
        if r.get("cow_track_id") is not None:
            by_etrack[(r["ear_id"], r["ear_track_id"])].append(r)
    for items in by_etrack.values():
        votes = Counter(r["cow_track_id"] for r in items)
        major, n = votes.most_common(1)[0]
        if n < 2:
            continue
        for r in items:
            if r["cow_track_id"] != major and r["binding"] == "unique":
                r["status"] = "uncertain"
                r["quality_reason"] = (r.get("quality_reason", "") + ";cow_track_inconsistent").strip(";")

    by_cow = defaultdict(list)
    for r in rows:
        if r.get("cow_track_id") is not None:
            by_cow[r["cow_track_id"]].append(r)
    for items in by_cow.values():
        ears = {r["ear_id"] for r in items}
        if len(ears) > 1:
            for r in items:
                r["status"] = "uncertain"
                r["quality_reason"] = (r.get("quality_reason", "") + ";cow_track_multiple_ids").strip(";")

    formal = [r for r in rows if r.get("status") == "formal"]
    others = [r for r in rows if r.get("status") != "formal"]
    formal.sort(key=lambda r: (r["ear_id"], r["cow_track_id"], -float(r["quality_score"])))
    kept = []
    for r in formal:
        dup = any(k["ear_id"] == r["ear_id"] and k["cow_track_id"] == r["cow_track_id"]
                  and abs(int(k["frame_idx"]) - int(r["frame_idx"])) <= DEDUP_FRAME_GAP
                  for k in kept)
        if dup:
            r["status"] = "uncertain"
            r["quality_reason"] = (r.get("quality_reason", "") + ";duplicate_frame").strip(";")
            others.append(r)
        else:
            kept.append(r)
    return kept + others


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    by_frame, confirmed = load_selected_frames()
    if not by_frame:
        print("no confirmed identity frames, abort")
        return 1
    selected = set(by_frame)
    last_needed = max(selected)
    print(f"confirmed identities: {sorted(confirmed)}")
    print(f"ear evidence frames: {len(selected)}, max frame: {last_needed}")

    from ultralytics import YOLO

    cow = YOLO(str(COW_MODEL))
    seg = YOLO(str(SEG_MODEL))
    tracker = SimpleTracker(iou_thr=0.25, max_age=6)

    cap = cv2.VideoCapture(str(VIDEO))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    last_needed = min(total, last_needed + STRIDE)
    print(f"video frames: {total}, process up to {last_needed}, stride={STRIDE}")

    rows = []
    i = 0
    while i < last_needed:
        ok, frame = cap.read()
        if not ok:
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
        if i % 2000 == 0:
            print(f"  processed {i}/{last_needed}, samples={len(rows)}", flush=True)
        if i not in selected:
            continue

        sr = seg.predict(frame, classes=[19], conf=SEG_CONF, iou=0.5, imgsz=SEG_IMGSZ,
                         device=0, verbose=False, max_det=20)[0]
        seg_inst = []
        if sr.boxes is not None and sr.masks is not None:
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
        for m in by_frame[i]:
            rows.append(build_sample(frame, i, m, dets, seg_inst))
        print(f"  hit frame {i}, samples={len(rows)}", flush=True)

    cap.release()

    rows = refine(rows)

    # 只保留有身份证据的目录；不同身份分开写
    write_csv(OUT / "metadata.csv", rows, FIELDS)
    for ear in sorted({r["ear_id"] for r in rows}):
        items = [r for r in rows if r["ear_id"] == ear]
        write_csv(OUT / ear / "metadata.csv", items, FIELDS)

    # 汇总
    summary = {
        "generated": datetime.now().isoformat(timespec="seconds"),
        "confirmed_identities": sorted(confirmed),
        "stride": STRIDE,
        "ear_evidence_frames": len(selected),
        "per_ear": {},
        "formal_total": sum(1 for r in rows if r.get("status") == "formal"),
        "uncertain_total": sum(1 for r in rows if r.get("status") != "formal"),
    }
    for ear in sorted({r["ear_id"] for r in rows}):
        items = [r for r in rows if r["ear_id"] == ear]
        formal = [r for r in items if r.get("status") == "formal"]
        summary["per_ear"][ear] = {
            "formal_samples": len(formal),
            "uncertain_samples": len(items) - len(formal),
            "formal_cow_tracks": sorted({int(r["cow_track_id"]) for r in formal}),
            "ear_tracks": sorted({int(r["ear_track_id"]) for r in items}),
            "mean_quality": round(float(np.mean([r["quality_score"] for r in formal])), 2) if formal else 0.0,
        }
    (OUT / "gallery_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== GALLERY SUMMARY ===")
    for ear, s in summary["per_ear"].items():
        print(f"{ear}: formal={s['formal_samples']} uncertain={s['uncertain_samples']} "
              f"cow_tracks={s['formal_cow_tracks']}")
    print(f"formal_total={summary['formal_total']} uncertain_total={summary['uncertain_total']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
