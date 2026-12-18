#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""针对 9_26 中 53 帧“耳标清晰但牛体关联失败”的样本做归因与分割改进。

不重跑全部 510 条耳标轨迹，只处理这 53 帧：
1. 复用旧图库 metadata 中标记为 uncertain 且 ear_is_clear=True 的记录；
2. 对每帧同时运行 1536 与 2048 两档牛体分割（retina mask），做碎片合并、
   孔洞填充与小连通域清理，判断耳标（头部）能否唯一关联到某个牛体；
3. 用 1536 牛体检测找到对应躯干框；旧 Track 可用则复用，否则在局部时间窗内
   独立重跟踪得到局部 Track（不依赖耳标可见）；
4. 通过同一质量标准与去重规则的样本写入新图库 data/cow_visual_gallery/9_26_improved/；
   不覆盖旧图库，失败样本写入 uncertain_attempts.csv；
5. 生成可视化归因页 reports/cow_segmentation_improvement/9_26_head_binding/index.html。

重要说明：9_26 中 87 个四位编号不代表 87 头已确认奶牛；只有 4 个编号
（0696/0699/0770/0795）与 9_25 的 15 个身份库可靠重合。
"""

from __future__ import annotations

import csv
import html
import json
import math
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
import os as _os  # noqa: E402  (P2-5 env var override)
VIDEO = Path(_os.environ.get("COW_EAR_TAG_PROJECT_ROOT", "/data1/cow_multiview_new/cow_ear_tag_detection")) / "raw_videos/9_26.mp4"
COW_MODEL = Path("/data1/cow_multiview_new/cow_multiview_new/models/detector/yolov8s_cow.pt")
SEG_MODEL = PROJECT / "external/yolov8s-seg.pt"
OLD = PROJECT / "data/cow_visual_gallery/9_26"
NEW = PROJECT / "data/cow_visual_gallery/9_26_improved"
REP = PROJECT / "reports/cow_segmentation_improvement/9_26_head_binding"

STRIDE = 10
BODY_IMGSZ, BODY_CONF = 1536, 0.20
SEG1_IMGSZ, SEG1_CONF = 1536, 0.30
SEG2_IMGSZ, SEG2_CONF = 2048, 0.15
MIN_COW_AREA = 8000
MIN_CROP_SIDE = 70
DEDUP_GAP = 30

FIELDS = [
    "sample_id", "source_stage", "recovery_method", "track_scope", "status",
    "ear_id", "cow_track_id", "ear_track_id", "frame_idx",
    "ear_bbox", "cow_bbox", "cow_conf", "binding", "seg_bbox", "match_iou",
    "ear_center_to_mask", "ear_mask_overlap", "mask_source", "mask_ratio",
    "mask_components", "crop_width", "crop_height", "blur_score", "brightness",
    "ear_ocr_conf", "ear_score", "quality_score", "quality_status", "quality_reason",
    "original_path", "masked_path", "mask_path", "overlay_path", "frame_path",
    "ear_tag_path", "source_video",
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


def bbox_dist_to_point(b, pt) -> float:
    dx = max(b[0] - pt[0], 0, pt[0] - b[2])
    dy = max(b[1] - pt[1], 0, pt[1] - b[3])
    return math.hypot(dx, dy)


class Reader:
    def __init__(self):
        self.cap = cv2.VideoCapture(str(VIDEO))

    def read(self, idx: int):
        for attempt in range(3):
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, idx - 1))
            ok, fr = self.cap.read()
            if ok and fr is not None:
                return fr
            self.cap.release()
            self.cap = cv2.VideoCapture(str(VIDEO))
            start = max(0, idx - 8 - attempt * 4)
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, start)
            got = None
            for _ in range(idx - start):
                ok, got = self.cap.read()
                if not ok:
                    got = None
                    break
            if got is not None:
                return got
        return None

    def close(self):
        self.cap.release()


class SimpleTracker:
    def __init__(self, iou_thr=0.25, max_age=8):
        self.iou_thr, self.max_age = iou_thr, max_age
        self.tracks, self.next_id, self.call = {}, 1, 0

    def update(self, dets):
        self.call += 1
        for tid in list(self.tracks):
            if self.call - self.tracks[tid]["last"] > self.max_age:
                del self.tracks[tid]
        pairs = []
        for di, d in enumerate(dets):
            for tid, t in self.tracks.items():
                s = iou(d["bbox"], t["bbox"])
                if s >= self.iou_thr:
                    pairs.append((s, di, tid))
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


def fill_and_clean(mask: np.ndarray, ear_center, H: int, W: int) -> np.ndarray:
    m = mask.astype(np.uint8)
    if m.shape != (H, W):
        m = cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(m)
    cv2.drawContours(filled, contours, -1, 1, -1)
    n, lab, st, _ = cv2.connectedComponentsWithStats(filled, 8)
    if n <= 1:
        return filled > 0
    largest = int(st[1:, cv2.CC_STAT_AREA].max())
    out = np.zeros_like(filled)
    for i in range(1, n):
        x, y, w, h, area = (int(st[i, c]) for c in
                            (cv2.CC_STAT_LEFT, cv2.CC_STAT_TOP,
                             cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT, cv2.CC_STAT_AREA))
        near = bbox_dist_to_point((x, y, x + w, y + h), ear_center) <= 35
        if area >= max(150, int(0.03 * largest)) or near:
            out[lab == i] = 1
    return out > 0


def mask_metrics(mask, ear_bbox, H, W):
    m8 = mask.astype(np.uint8)
    if m8.shape != (H, W):
        m8 = cv2.resize(m8, (W, H), interpolation=cv2.INTER_NEAREST)
    dt = cv2.distanceTransform(1 - m8, cv2.DIST_L2, 5)
    ec = ((ear_bbox[0] + ear_bbox[2]) / 2, (ear_bbox[1] + ear_bbox[3]) / 2)
    x, y = int(round(ec[0])), int(round(ec[1]))
    d = float(dt[min(H - 1, max(0, y)), min(W - 1, max(0, x))])
    x1, y1 = max(0, int(ear_bbox[0])), max(0, int(ear_bbox[1]))
    x2, y2 = min(W, int(ear_bbox[2])), min(H, int(ear_bbox[3]))
    inter = int(m8[y1:y2, x1:x2].sum())
    area = max(1, (x2 - x1) * (y2 - y1))
    comps = int(cv2.connectedComponents(m8, 8)[0] - 1)
    return d, inter / area, comps, int(m8.sum())


def collect_candidates(frame, ear_bbox, seg_model):
    H, W = frame.shape[:2]
    ec = ((ear_bbox[0] + ear_bbox[2]) / 2, (ear_bbox[1] + ear_bbox[3]) / 2)
    raw = []
    for tag, imgsz, conf, retina in (("seg1536", SEG1_IMGSZ, SEG1_CONF, False),
                                     ("seg2048", SEG2_IMGSZ, SEG2_CONF, True)):
        r = seg_model.predict(frame, classes=[19], conf=conf, iou=0.5, imgsz=imgsz,
                              retina_masks=retina, device=0, verbose=False, max_det=25)[0]
        if r.boxes is None or r.masks is None:
            continue
        for box, c, mask in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(),
                                r.masks.data.cpu().numpy()):
            cleaned = fill_and_clean(mask, ec, H, W)
            ys, xs = np.where(cleaned)
            if len(xs) == 0:
                continue
            bb = [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]
            d, ov, comps, area = mask_metrics(cleaned, ear_bbox, H, W)
            raw.append({"bbox": bb, "mask": cleaned, "conf": float(c), "scale": tag,
                        "d": d, "overlap": ov, "components": comps, "area": area})
    # 合并同一头牛的多尺度/重复实例
    merged = []
    for c in sorted(raw, key=lambda x: (-x["overlap"], x["d"])):
        hit = None
        for m in merged:
            if iou(c["bbox"], m["bbox"]) > 0.55 or \
                    (c["mask"] & m["mask"]).sum() / max(1, (c["mask"] | m["mask"]).sum()) > 0.5:
                hit = m
                break
        if hit is None:
            merged.append(dict(c))
        else:
            hit["mask"] = hit["mask"] | c["mask"]
            ys, xs = np.where(hit["mask"])
            hit["bbox"] = [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]
            hit["conf"] = max(hit["conf"], c["conf"])
            hit["scales"] = hit.get("scales", [hit["scale"]]) + [c["scale"]]
    for m in merged:
        d, ov, comps, area = mask_metrics(m["mask"], ear_bbox, H, W)
        m.update(d=d, overlap=ov, components=comps, area=area)
    return merged


def choose_candidate(cands):
    if not cands:
        return None, "no_cow_mask"
    strong = [c for c in cands if c["overlap"] >= 0.50]
    if len(strong) == 1:
        return strong[0], "unique_overlap"
    if len(strong) > 1:
        return None, f"multiple_masks_strong({len(strong)})"
    near = sorted([c for c in cands if c["d"] <= 25], key=lambda x: x["d"])
    if not near:
        return None, "no_mask_near_ear"
    if len(near) == 1:
        return near[0], "unique_near"
    d0, d1 = near[0]["d"], near[1]["d"]
    if d0 <= 10 and (d1 >= 2 * d0 + 40 or d1 >= 200):
        return near[0], "unique_near"
    return None, f"multiple_masks_near({d0:.0f},{d1:.0f})"


def map_to_body(seg_bbox, body_boxes):
    if not body_boxes:
        return None, 0.0
    scored = sorted(((iou(b["bbox"], seg_bbox), i) for i, b in enumerate(body_boxes)), reverse=True)
    best_iou, bi = scored[0]
    second = scored[1][0] if len(scored) > 1 else 0.0
    if best_iou >= 0.20 and not (second >= best_iou * 0.9 and second >= 0.20):
        return body_boxes[bi], best_iou
    # 中心包含兜底
    scx, scy = (seg_bbox[0] + seg_bbox[2]) / 2, (seg_bbox[1] + seg_bbox[3]) / 2
    inside = [b for b in body_boxes if b["bbox"][0] <= scx <= b["bbox"][2]
              and b["bbox"][1] <= scy <= b["bbox"][3]]
    if len(inside) == 1:
        return inside[0], max(best_iou, 0.20)
    return None, best_iou


def local_track_id(reader_factory, fidx, body_bbox, cow_model, total):
    start = max(0, fidx - 160)
    end = min(total, fidx + 160)
    cap = cv2.VideoCapture(str(VIDEO))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start - 1 if start > 0 else 0)
    tracker = SimpleTracker(iou_thr=0.25, max_age=8)
    best_iou, best_tid = 0.0, None
    i = start
    while i <= end:
        ok, frame = cap.read()
        if not ok:
            break
        if i % STRIDE == 0:
            r = cow_model.predict(frame, conf=BODY_CONF, iou=0.5, imgsz=BODY_IMGSZ,
                                  device=0, verbose=False, max_det=25)[0]
            dets = []
            if r.boxes is not None:
                for b, c in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()):
                    if (b[2] - b[0]) * (b[3] - b[1]) < MIN_COW_AREA:
                        continue
                    dets.append({"bbox": [float(v) for v in b], "conf": float(c)})
            tracker.update(dets)
            if abs(i - fidx) <= STRIDE:
                for d in dets:
                    s = iou(d["bbox"], body_bbox)
                    if s > best_iou:
                        best_iou, best_tid = s, d["track_id"]
        i += 1
    cap.release()
    if best_tid is None or best_iou < 0.5:
        return None
    return f"L{start // 10:05d}_{best_tid}"


def save_gallery(frame, frame_idx, row, cand, body, track_id, track_scope, rec_method):
    ear = row["ear_id"]
    ear_bbox = json.loads(row["ear_bbox"])
    H, W = frame.shape[:2]
    cow_bbox = body["bbox"]
    mask = cand["mask"]
    x1, y1, x2, y2 = [int(round(v)) for v in cow_bbox]
    pad = int(0.06 * ((x2 - x1) + (y2 - y1)) / 2)
    x1, y1 = max(0, x1 - pad), max(0, y1 - pad)
    x2, y2 = min(W, x2 + pad), min(H, y2 + pad)
    if x2 - x1 < MIN_CROP_SIDE or y2 - y1 < MIN_CROP_SIDE:
        return None, "crop_too_small"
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
    brightness = float(gray.mean())
    partial = (cow_bbox[0] <= 8 or cow_bbox[1] <= 8 or
               cow_bbox[2] >= W - 8 or cow_bbox[3] >= H - 8)
    reasons = []
    # 牛体完整性门槛：拒绝只露出头/颈的小框，避免把头部当牛体样本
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
    status = "formal" if not reasons else "uncertain"
    sid = f"926_{ear}_f{frame_idx:05d}_et{int(row['ear_track_id']):05d}_imp"
    d = NEW / ear
    for sub in ("original_crops", "masked_crops", "masks", "overlays", "evidence", "ear_evidence"):
        (d / sub).mkdir(parents=True, exist_ok=True)
    op = d / "original_crops" / f"{sid}.jpg"
    mp = d / "masked_crops" / f"{sid}.png"
    mkp = d / "masks" / f"{sid}.png"
    ovp = d / "overlays" / f"{sid}.jpg"
    cv2.imwrite(str(op), crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
    cv2.imwrite(str(mp), masked)
    cv2.imwrite(str(mkp), (mm.astype(np.uint8) * 255))
    ov = crop.copy()
    ov[mm] = (0.45 * crop[mm] + 0.55 * np.array([30, 30, 220])).astype(np.uint8)
    cv2.imwrite(str(ovp), ov, [cv2.IMWRITE_JPEG_QUALITY, 90])
    # 全帧证据
    full = frame.copy()
    cv2.rectangle(full, (int(cow_bbox[0]), int(cow_bbox[1])),
                  (int(cow_bbox[2]), int(cow_bbox[3])), (0, 200, 0), 5)
    cv2.rectangle(full, (int(ear_bbox[0]), int(ear_bbox[1])),
                  (int(ear_bbox[2]), int(ear_bbox[3])), (0, 0, 255), 4)
    cv2.putText(full, f"{ear} f{frame_idx} cow={track_id}", (22, 56),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
    fp = d / "evidence" / f"{sid}_frame.jpg"
    cv2.imwrite(str(fp), cv2.resize(full, (1600, int(H * 1600 / W)),
                                    interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 86])
    # 耳标放大
    ex1, ey1, ex2, ey2 = [int(v) for v in ear_bbox]
    ep = int(max(12, 0.55 * max(ex2 - ex1, ey2 - ey1)))
    etc = frame[max(0, ey1 - ep):min(H, ey2 + ep), max(0, ex1 - ep):min(W, ex2 + ep)]
    tagp = d / "ear_evidence" / f"{sid}_ear_tag.png"
    if etc.size:
        cv2.imwrite(str(tagp), cv2.resize(etc, None, fx=5, fy=5,
                                          interpolation=cv2.INTER_LANCZOS4))
    ear_score = float(row.get("ear_score") or 0)
    mask_q = 1.0 if 0.15 <= ratio <= 0.88 else 0.5
    q = 100 * (0.45 * ear_score / 100 + 0.25 * min(blur / 800, 1)
               + 0.15 * body["conf"] + 0.15 * mask_q)
    return {
        "sample_id": sid, "source_stage": "recovered", "recovery_method": rec_method,
        "track_scope": track_scope, "status": status,
        "ear_id": ear, "cow_track_id": track_id, "ear_track_id": int(row["ear_track_id"]),
        "frame_idx": frame_idx, "ear_bbox": row["ear_bbox"],
        "cow_bbox": json.dumps([round(v, 1) for v in cow_bbox]),
        "cow_conf": round(body["conf"], 4), "binding": "seg_mask_unique",
        "seg_bbox": json.dumps([round(v, 1) for v in cand["bbox"]]),
        "match_iou": round(iou(cand["bbox"], cow_bbox), 4),
        "ear_center_to_mask": round(cand["d"], 1),
        "ear_mask_overlap": round(cand["overlap"], 3),
        "mask_source": "seg_improved", "mask_ratio": round(ratio, 4),
        "mask_components": comps, "crop_width": x2 - x1, "crop_height": y2 - y1,
        "blur_score": round(blur, 2), "brightness": round(brightness, 2),
        "ear_ocr_conf": row.get("ear_ocr_conf", ""), "ear_score": row.get("ear_score", ""),
        "quality_score": round(float(np.clip(q, 0, 100)), 2),
        "quality_status": "candidate" if status == "formal" else "needs_review",
        "quality_reason": ";".join(reasons),
        "original_path": str(op.relative_to(NEW)), "masked_path": str(mp.relative_to(NEW)),
        "mask_path": str(mkp.relative_to(NEW)),
        "overlay_path": str(ovp.relative_to(NEW)), "frame_path": str(fp.relative_to(NEW)),
        "ear_tag_path": str(tagp.relative_to(NEW)) if etc.size else "",
        "source_video": str(VIDEO),
    }, "ok"


def main() -> int:
    NEW.mkdir(parents=True, exist_ok=True)
    REP.mkdir(parents=True, exist_ok=True)
    old_rows = read_csv(OLD / "metadata.csv")
    old_formal = [r for r in old_rows if r["status"] == "formal"]
    fails = [r for r in old_rows
             if r["status"] != "formal" and r.get("ear_is_clear") == "True"
             and r["quality_reason"] != "duplicate_frame"]
    print(f"old formal={len(old_formal)}, failure frames={len(fails)}")

    from ultralytics import YOLO
    cow = YOLO(str(COW_MODEL))
    seg = YOLO(str(SEG_MODEL))
    reader = Reader()
    cap = cv2.VideoCapture(str(VIDEO))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    attrib = []
    recovered = []
    try:
        for n, r in enumerate(fails, 1):
            fidx = int(r["frame_idx"])
            ear_bbox = json.loads(r["ear_bbox"])
            frame = reader.read(fidx)
            if frame is None:
                attrib.append({**r, "outcome": "uncertain", "uncertain_reason": "read_failed"})
                continue
            H, W = frame.shape[:2]
            # 牛体检测
            br = cow.predict(frame, conf=BODY_CONF, iou=0.5, imgsz=BODY_IMGSZ,
                             device=0, verbose=False, max_det=25)[0]
            body_boxes = []
            if br.boxes is not None:
                for b, c in zip(br.boxes.xyxy.cpu().numpy(), br.boxes.conf.cpu().numpy()):
                    if (b[2] - b[0]) * (b[3] - b[1]) < MIN_COW_AREA:
                        continue
                    body_boxes.append({"bbox": [float(v) for v in b], "conf": float(c)})
            cands = collect_candidates(frame, ear_bbox, seg)
            chosen, why = choose_candidate(cands)
            base = {**r, "improved_candidates": len(cands)}
            if chosen is None:
                base.update(outcome="uncertain", uncertain_reason=why)
                attrib.append(base)
                continue
            body, miou = map_to_body(chosen["bbox"], body_boxes)
            if body is None:
                base.update(outcome="uncertain", uncertain_reason="seg_cow_no_body_box",
                            seg_d=round(chosen["d"], 1), seg_overlap=round(chosen["overlap"], 3))
                attrib.append(base)
                continue
            # Track：旧 Track 吻合则复用，否则局部独立重跟踪
            track_id, scope = None, ""
            if r.get("cow_track_id") and r.get("cow_bbox"):
                oldb = json.loads(r["cow_bbox"])
                if iou(oldb, body["bbox"]) >= 0.35:
                    track_id, scope = r["cow_track_id"], "original"
            if track_id is None:
                tid = local_track_id(None, fidx, body["bbox"], cow, total)
                if tid is not None:
                    track_id, scope = tid, "local"
            if track_id is None:
                base.update(outcome="uncertain", uncertain_reason="no_independent_track",
                            seg_d=round(chosen["d"], 1), seg_overlap=round(chosen["overlap"], 3),
                            body_conf=round(body["conf"], 3))
                attrib.append(base)
                continue
            sample, msg = save_gallery(frame, fidx, r, chosen, body, track_id, scope,
                                       "improved_mask_2048")
            base.update(outcome=("recovered" if sample and sample["status"] == "formal" else "uncertain"),
                        uncertain_reason=("" if sample and sample["status"] == "formal" else
                                          (sample["quality_reason"] if sample else msg)),
                        seg_d=round(chosen["d"], 1), seg_overlap=round(chosen["overlap"], 3),
                        seg_components=chosen["components"], body_conf=round(body["conf"], 3),
                        match_iou=round(miou, 3),
                        new_track=track_id, track_scope=scope,
                        new_sample=sample["sample_id"] if sample else "",
                        new_overlay=sample["overlay_path"] if sample else "",
                        new_mask=sample["mask_path"] if sample else "",
                        new_frame=sample["frame_path"] if sample else "")
            attrib.append(base)
            if sample and sample["status"] == "formal":
                recovered.append(sample)
            if n % 10 == 0:
                print(f"  processed {n}/{len(fails)}", flush=True)
    finally:
        reader.close()

    # ---------------- 去重 ----------------
    def key_old(r):
        return (r["ear_id"], int(r["ear_track_id"]), int(r["frame_idx"]))

    kept = []
    for r in sorted(recovered, key=lambda x: -float(x["quality_score"])):
        dup_old = any(r["ear_id"] == o["ear_id"]
                      and abs(int(r["frame_idx"]) - int(o["frame_idx"])) <= DEDUP_GAP
                      for o in old_formal)
        dup_new = any(r["ear_id"] == k["ear_id"]
                      and abs(int(r["frame_idx"]) - int(k["frame_idx"])) <= DEDUP_GAP
                      for k in kept)
        if dup_old or dup_new:
            r["dedup_status"] = "duplicate_of_formal"
            continue
        r["dedup_status"] = "kept"
        kept.append(r)
    for r in recovered:
        r.setdefault("dedup_status", "duplicate_of_formal")
    kept_ids = {r["sample_id"] for r in kept}
    for a in attrib:
        if a.get("outcome") == "recovered":
            a["dedup_status"] = "kept" if a.get("new_sample") in kept_ids else "duplicate"
    dedup_dropped = len(recovered) - len(kept)
    # 只把保留样本写入新图库 metadata
    write_csv(NEW / "metadata.csv", kept, FIELDS)
    # 合并清单：旧 43 formal + 新 recovered（绝对路径）
    combined = []
    for o in old_formal:
        d = dict(o)
        for k in ("original_path", "masked_path", "mask_path", "overlay_path", "frame_path", "ear_tag_path"):
            if d.get(k):
                d[k] = str((OLD / d[k]).resolve())
        d["source_stage"] = "original"
        combined.append(d)
    for r in kept:
        d = {k: r.get(k, "") for k in FIELDS + ["dedup_status"]}
        for k in ("original_path", "masked_path", "mask_path", "overlay_path",
                  "frame_path", "ear_tag_path"):
            if d.get(k):
                d[k] = str((NEW / d[k]).resolve())
        combined.append(d)
    write_csv(NEW / "metadata_combined.csv", combined, FIELDS + ["dedup_status"])

    # uncertain 尝试记录
    unc_attempts = [a for a in attrib if a.get("outcome") != "recovered"]
    write_csv(NEW / "uncertain_attempts.csv", unc_attempts,
              ["sample_id", "ear_id", "ear_track_id", "frame_idx", "quality_reason",
               "outcome", "uncertain_reason", "seg_d", "seg_overlap", "seg_components",
               "body_conf", "match_iou", "new_track", "track_scope"])

    # ---------------- 统计 ----------------
    outcomes = Counter(a.get("outcome") for a in attrib)
    by_reason = defaultdict(Counter)
    for a in attrib:
        by_reason[a.get("quality_reason")][a.get("outcome")] += 1
    fixed_multi = sum(1 for a in attrib
                      if a.get("quality_reason") == "multi_component" and a.get("outcome") == "recovered")
    head_far = sum(1 for a in attrib
                   if a.get("quality_reason") in ("ear_far_from_all_cows", "seg_cow_no_track")
                   and a.get("outcome") == "recovered")
    summary = {
        "generated": datetime.now().isoformat(timespec="seconds"),
        "failure_frames": len(fails),
        "recovered_total": len(recovered),
        "recovered_after_dedup": len(kept),
        "dedup_dropped": dedup_dropped,
        "recovered_original_track": sum(1 for r in kept if r["track_scope"] == "original"),
        "recovered_local_track": sum(1 for r in kept if r["track_scope"] == "local"),
        "still_uncertain": len(fails) - len(recovered),
        "multi_component_fixed": fixed_multi,
        "head_association_recovered": head_far,
        "outcomes": dict(outcomes),
        "by_reason": {k: dict(v) for k, v in by_reason.items()},
        "note": "9_26 的 87 个四位编号不等于 87 头已确认奶牛；仅 0696/0699/0770/0795 与 9_25 身份库可靠重合。",
        "new_gallery_samples": {r["ear_id"]: sum(1 for x in kept if x["ear_id"] == r["ear_id"])
                                for r in kept},
    }
    (NEW / "gallery_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (REP / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    attr_fields = []
    for a in attrib:
        for k in a:
            if k not in attr_fields:
                attr_fields.append(k)
    write_csv(REP / "attribution.csv", attrib, attr_fields)

    # ---------------- HTML ----------------
    cards = []
    for a in attrib:
        out = a.get("outcome", "uncertain")
        cls = "ok" if out == "recovered" else "bad"
        reason = a.get("uncertain_reason") or ""
        if out == "recovered":
            concl = ("已重新关联成功；去重保留，进入新图库"
                     if a.get("dedup_status") == "kept"
                     else "已重新关联成功；与既有正式样本近重复，去重剔除")
        else:
            concl = "仍 uncertain：" + (reason or "")
        full_rel = ""
        if a.get("new_sample"):
            # 从新图库引用
            full_rel = ""
        old_base = "../../../data/cow_visual_gallery/9_26/"
        new_base = "../../../data/cow_visual_gallery/9_26_improved/"
        base_link = ""
        if a.get("overlay_path"):
            base_link = (f"<a href='{old_base}{html.escape(a['overlay_path'])}' "
                         f"target='_blank'>原 Mask 叠加</a> ｜ ")
        new_link = ""
        if a.get("new_overlay"):
            new_link = (f"<a href='{new_base}{html.escape(a['new_overlay'])}' target='_blank'>"
                        f"改进后牛体 Mask</a> ｜ "
                        f"<a href='{new_base}{html.escape(a['new_frame'])}' target='_blank'>新证据帧</a> ｜ ")
        cards.append(f"""
        <div class="card" data-out="{out}">
          <div class="top"><b class="mono">Ear {a['ear_id']} · Track {a['ear_track_id']}</b>
            <span class="tag {cls}">{out}</span></div>
          <div class="body">
            <div class="kv"><span>Frame <b>{a['frame_idx']}</b></span>
              <span>原失败原因 <b>{html.escape(a['quality_reason'])}</b></span>
              <span>旧牛体Track <b>{a.get('cow_track_id') or '—'}</b></span></div>
            <div class="kv"><span>seg 距离 <b>{a.get('seg_d','—')}</b> px</span>
              <span>耳标-mask 重叠 <b>{a.get('seg_overlap','—')}</b></span>
              <span>mask 连通域 <b>{a.get('seg_components','—')}</b></span>
              <span>牛体框conf <b>{a.get('body_conf','—')}</b></span></div>
            <div class="kv"><span>新Track <b>{a.get('new_track') or '—'}</b> ({a.get('track_scope','—')})</span>
              <span>匹配IoU <b>{a.get('match_iou','—')}</b></span></div>
            <div class="kv" style="color:#e6a25f"><span>结论：{html.escape(concl)}</span></div>
            <div class="kv"><span>{base_link}{new_link}
              <a href='{old_base}{html.escape(a.get('frame_path') or '')}' target='_blank'>全帧证据</a> ｜
              <a href='{old_base}{html.escape(a.get('ear_tag_path') or '')}' target='_blank'>耳标放大</a></span></div>
          </div>
        </div>""")

    body = f"""
    <header><h1>9_26 头部耳标 → 牛体关联改进归因</h1>
      <div class="sub">仅处理 53 帧“耳标清晰但关联失败”样本；不重跑 510 条耳标轨迹。
      生成 {datetime.now().strftime('%Y-%m-%d %H:%M')}</div></header>
    <div class="wrap">
      <div class="warnbox">
        <b>研究结论：</b>现有 COCO 牛体分割模型在提高分辨率（2048, retina mask）并清理碎片后，
        可以把耳标所在的头部与对应牛体 mask 关联起来。真正的瓶颈是
        <b>牛体躯干检测框不含头部</b> 以及 <b>掩码碎片化</b>，而不是分割模型完全看不到头。
        共 {len(fails)} 帧失败样本中，{len(recovered)} 帧重新关联成功
        （去重后进入新图库 {len(kept)} 条），{len(fails) - len(recovered)} 帧仍无法可靠关联。
      </div>
      <div class="stats">
        <div class="stat"><b>{len(fails)}</b><span>失败帧</span></div>
        <div class="stat"><b>{len(recovered)}</b><span>重新关联成功</span></div>
        <div class="stat"><b>{len(kept)}</b><span>去重后入新库</span></div>
        <div class="stat"><b>{fixed_multi}</b><span>Mask 碎片修复</span></div>
        <div class="stat"><b>{head_far}</b><span>头部/远处牛体恢复</span></div>
        <div class="stat"><b>{len(fails) - len(recovered)}</b><span>仍 uncertain</span></div>
      </div>
      <p class="sub">说明：9_26 的 87 个四位编号不等于 87 头已确认奶牛；仅 0696、0699、0770、0795
      与 9_25 的 15 个身份库可靠重合，其余编号需独立登记或进一步核验。</p>
      <h2>逐帧归因（{len(fails)} 帧）</h2>
      <div class="grid">{''.join(cards)}</div>
    </div>"""
    (REP / "index.html").write_text(html_page("9_26 头部耳标关联改进", body), encoding="utf-8")

    print("\n=== SUMMARY ===")
    print(json.dumps({k: v for k, v in summary.items()
                      if k not in ("by_reason",)}, ensure_ascii=False, indent=2))
    print(f"HTML: {REP / 'index.html'}")
    print(f"NEW gallery: {NEW}")
    return 0


def html_page(title, body):
    return f"""<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{html.escape(title)}</title>
<style>
body{{margin:0;background:#0e1014;color:#e6e8ec;font-family:-apple-system,"Segoe UI","Noto Sans SC",sans-serif}}
header{{position:sticky;top:0;z-index:10;background:#161a21;border-bottom:1px solid #2a303a;padding:14px 24px}}
h1{{margin:0 0 4px;font-size:21px}} h2{{font-size:17px;margin:26px 0 12px}}
.sub{{color:#98a2b3;font-size:12.5px}}
.wrap{{padding:18px 24px 60px}}
.warnbox{{background:#1c2635;border:1px solid #35506f;color:#cfe0f2;padding:12px 16px;border-radius:9px;margin:8px 0 14px;font-size:13px;line-height:1.7}}
.stats{{display:grid;grid-template-columns:repeat(auto-fill,minmax(150px,1fr));gap:10px;margin:12px 0}}
.stat{{background:#171b22;border:1px solid #2a303a;border-radius:9px;padding:12px 14px}}
.stat b{{display:block;font-size:23px;color:#fff}} .stat span{{font-size:12px;color:#98a2b3}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(360px,1fr));gap:14px}}
.card{{background:#171b22;border:1px solid #2a303a;border-radius:10px;overflow:hidden}}
.card .top{{padding:9px 12px;border-bottom:1px solid #2a303a;display:flex;justify-content:space-between}}
.card .body{{padding:10px 12px}}
.tag{{font-size:11px;padding:2px 8px;border-radius:12px;font-weight:600}}
.ok{{background:#12351f;color:#61dd8b;border:1px solid #2c6a42}}
.bad{{background:#3a1717;color:#ee7b7b;border:1px solid #733030}}
.mono{{font-family:ui-monospace,Menlo,Consolas,monospace}}
.kv{{display:flex;flex-wrap:wrap;gap:10px;font-size:12px;color:#aab4c2;margin-top:7px}}
.kv b{{color:#fff}}
a{{color:#6eb3ff;text-decoration:none}} a:hover{{text-decoration:underline}}
</style></head><body>{body}</body></html>"""


if __name__ == "__main__":
    raise SystemExit(main())
