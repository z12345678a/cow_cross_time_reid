#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""重建 9_26 耳标身份登记证据（只读复用旧 OCR，不重复跑完整视频 OCR）。

背景问题：旧 best_frame.jpg / track_representatives 只有 70×58 ~ 91×72，
裁剪偏小且未从原始帧重新裁，不能作为身份登记依据。

本脚本：
1. 读取 candidate_pool/9_26/*/ocr_results.json 的检测框与 OCR 结果；
2. 回到 9_26 原始视频（2560×1440），从原始帧重新裁剪耳标（检测框 ∪ 黄色耳标
   连通域，再外扩 padding，高分辨率保存、5 倍放大）；
3. 检查检测框是否完整覆盖黄色耳标（四边越界像素）；
4. 对每一帧计算与 OCR 置信度无关的图像质量指标（清晰度、耳标像素面积、对比度），
   综合评分，并按耳标轨迹挑选最清晰、帧距分散的代表帧；
5. 输出连续帧裁剪对照（原始帧序列，验证读数稳定性）；
6. 只用“多轨迹一致 + 多帧清晰一致 + 票型无强冲突”确认身份，不因单帧 OCR
   置信度高而确认；
7. 生成 cow_ear_tag_detection/ear_id_candidates/9_26/identity_registration/ 下的总览页、单身份页、
   逐帧指标 CSV、身份汇总 CSV 与近似编号 uncertain 清单。

严格只读 9_25 与旧 9_26 OCR 资产，不覆盖任何旧结果。
"""

from __future__ import annotations

import csv
import html
import json
import shutil
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
import os as _os  # noqa: E402  (P2-5 env var override for cross-project dep)
_BASE = Path(_os.environ.get("COW_EAR_TAG_PROJECT_ROOT", "/data1/cow_multiview_new/cow_ear_tag_detection"))
VIDEO = _BASE / "raw_videos/9_26.mp4"
CAND = _BASE / "candidate_pool/9_26"
EID_DIR = _BASE / "ear_id_candidates/9_26"
GALLERY_TRAIN = PROJECT / "outputs/09_reid_baseline/train_manifest.csv"
EAR_TAG = _BASE
OUT = EAR_TAG / "ear_id_candidates/9_26/identity_registration"
FRAMES = OUT / "frames"
TAGS = OUT / "tags"
SEQ = OUT / "sequence"

# 颜色阈值：耳标为浅黄/米黄色塑料牌，背景多为深色牛体或地面
YEL_LO, YEL_HI = (8, 30, 85), (50, 255, 255)

MIN_TRACKS_CONFIRM = 2          # 至少两条独立耳标轨迹
MIN_CLEAR_FRAMES = 3            # 至少三帧清晰一致读数
VOTE_SHARE_MIN = 0.70           # 该 Ear ID 在 4 位读数中的占比
TRACK_CONSISTENCY_MIN = 0.60    # 单轨迹内部一致率
DET_CONF_MIN = 0.45
OCR_CONF_MIN = 0.80
OCR_CONF_CLEAR = 0.85
MIN_TAG_AREA = 200              # 耳标黄色区域最小像素数
MIN_INSIDE_RATIO = 0.55         # 耳标连通域落在检测框内的比例
MIN_SCORE_CLEAR = 45.0          # 综合质量分阈值（清晰度主导）
MAX_REP_FRAMES = 12
MAX_PER_TRACK = 2
MIN_REP_FRAME_GAP = 50


def read_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def load_gallery_ids() -> set[str]:
    return {r["ear_id"] for r in read_csv(GALLERY_TRAIN)}


def load_tracks(gallery_ids: set[str]) -> list[dict]:
    tracks = []
    for p in sorted(CAND.glob("track_*/ocr_results.json")):
        try:
            j = json.loads(p.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        winner = (j.get("vote_winner") or "").strip()
        if winner not in gallery_ids:
            continue
        frames = [f for f in j.get("all_frames", []) if (f.get("ocr_digit") or "").strip()]
        four = [f for f in frames if len(f["ocr_digit"]) == 4]
        winner_votes = sum(1 for f in four if f["ocr_digit"] == winner)
        consistency = winner_votes / len(four) if four else 0.0
        tracks.append({
            "ear_id": winner,
            "track_id": int(j["track_id"]),
            "json_path": str(p),
            "frames": j.get("all_frames", []),
            "four_digit_frames": four,
            "consistency": consistency,
            "votes": j.get("vote_distribution", {}),
        })
    return tracks


class FrameReader:
    """带损坏帧恢复的随机读帧器。"""

    def __init__(self, path: Path):
        self.path = str(path)
        self.cap = cv2.VideoCapture(self.path)
        if not self.cap.isOpened():
            raise RuntimeError(f"cannot open video: {self.path}")

    def close(self):
        self.cap.release()

    def read(self, frame_idx: int):
        for attempt in range(3):
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, frame_idx - 1))
            ok, frame = self.cap.read()
            if ok and frame is not None:
                return frame
            self.cap.release()
            self.cap = cv2.VideoCapture(self.path)
            # 从稍前位置顺序读取，绕开损坏 GOP
            start = max(0, frame_idx - 8 - attempt * 4)
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, start)
            got = None
            for _ in range(frame_idx - start):
                ok, got = self.cap.read()
                if not ok:
                    got = None
                    break
            if got is not None:
                return got
        return None


def tag_component(roi: np.ndarray, det_box_local: tuple[float, float, float, float]):
    """在 ROI 内找与检测框重叠最多的黄色连通域，返回其局部 bbox 与掩码。"""
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, YEL_LO, YEL_HI)
    k = max(3, int(round(min(roi.shape[:2]) * 0.04)) | 1)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    if n <= 1:
        return None
    dx1, dy1, dx2, dy2 = det_box_local
    best, best_overlap = None, 0
    for i in range(1, n):
        x, y, w, h, area = (int(st[i, c]) for c in
                            (cv2.CC_STAT_LEFT, cv2.CC_STAT_TOP,
                             cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT, cv2.CC_STAT_AREA))
        if area < 60:
            continue
        ix1, iy1 = max(x, dx1), max(y, dy1)
        ix2, iy2 = min(x + w, dx2), min(y + h, dy2)
        overlap = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        # 重叠占连通域比例优先，其次占检测框比例
        score = overlap / max(area, 1) + overlap / max((dx2 - dx1) * (dy2 - dy1), 1)
        if score > best_overlap:
            best_overlap = score
            best = (i, (x, y, x + w, y + h), area)
    if best is None:
        return None
    i, box, area = best
    comp = (lab == i)
    return box, area, comp


def focus_measure(crop: np.ndarray) -> tuple[float, float, float]:
    """清晰度（归一化到 160×160，消除尺度影响）+ 对比度 + 亮度。"""
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    norm = cv2.resize(gray, (160, 160), interpolation=cv2.INTER_CUBIC)
    sharp = float(cv2.Laplacian(norm, cv2.CV_64F).var())
    contrast = float(gray.std())
    bright = float(gray.mean())
    return sharp, contrast, bright


def analyze_frame(reader: FrameReader, ear: str, track: dict, f: dict) -> dict | None:
    fidx = int(f["frame_idx"])
    bbox = [float(v) for v in f["bbox"]]
    det_conf = float(f.get("det_conf") or 0)
    ocr_digit = str(f.get("ocr_digit") or "")
    ocr_conf = float(f.get("ocr_conf") or 0)
    frame = reader.read(fidx)
    if frame is None:
        return None
    H, W = frame.shape[:2]
    x1, y1, x2, y2 = bbox
    bw, bh = x2 - x1, y2 - y1
    pad = int(max(14, 0.40 * max(bw, bh)))
    rx1, ry1 = max(0, int(x1) - pad), max(0, int(y1) - pad)
    rx2, ry2 = min(W, int(x2) + pad), min(H, int(y2) + pad)
    roi = frame[ry1:ry2, rx1:rx2]
    if roi.size == 0:
        return None
    det_local = (x1 - rx1, y1 - ry1, x2 - rx1, y2 - ry1)
    tc = tag_component(roi, det_local)
    if tc is None:
        return {"ear_id": ear, "track_id": track["track_id"], "frame_idx": fidx,
                "usable": False, "reject_reason": "no_yellow_tag",
                "ocr_digit": ocr_digit, "ocr_conf": ocr_conf, "det_conf": det_conf,
                "track_consistency": round(track["consistency"], 4),
                "bbox": bbox, "evidence_json": track["json_path"]}
    (tx1, ty1, tx2, ty2), tag_area, comp = tc
    tag_abs = (rx1 + tx1, ry1 + ty1, rx1 + tx2, ry1 + ty2)

    # 耳标像素落在检测框内的比例
    ix1, iy1 = max(tag_abs[0], x1), max(tag_abs[1], y1)
    ix2, iy2 = min(tag_abs[2], x2), min(tag_abs[3], y2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    inside = inter / max((tag_abs[2] - tag_abs[0]) * (tag_abs[3] - tag_abs[1]), 1)

    # 检测框对耳标的四边截断量（像素）
    ext_l = int(round(x1 - tag_abs[0]))
    ext_r = int(round(tag_abs[2] - x2))
    ext_t = int(round(y1 - tag_abs[1]))
    ext_b = int(round(tag_abs[3] - y2))
    clip_tol = max(2, int(0.06 * max(bw, bh)))
    clips = [s for s, e in (("left", ext_l), ("right", ext_r),
                            ("top", ext_t), ("bottom", ext_b)) if e > clip_tol]

    # 证据裁剪区域 = 检测框 ∪ 耳标连通域，再外扩
    ux1, uy1 = min(x1, tag_abs[0]), min(y1, tag_abs[1])
    ux2, uy2 = max(x2, tag_abs[2]), max(y2, tag_abs[3])
    pad2 = max(10, 0.18 * max(ux2 - ux1, uy2 - uy1))
    cx1, cy1 = max(0, int(ux1 - pad2)), max(0, int(uy1 - pad2))
    cx2, cy2 = min(W, int(ux2 + pad2)), min(H, int(uy2 + pad2))
    crop = frame[cy1:cy2, cx1:cx2].copy()
    if crop.size == 0:
        return None
    sharp, contrast, bright = focus_measure(crop)

    near_edge = (bbox[0] < 6 or bbox[1] < 6 or bbox[2] > W - 6 or bbox[3] > H - 6)
    return {
        "ear_id": ear, "track_id": track["track_id"], "frame_idx": fidx,
        "usable": True,
        "ocr_digit": ocr_digit, "ocr_conf": round(ocr_conf, 4),
        "det_conf": round(det_conf, 4),
        "track_consistency": round(track["consistency"], 4),
        "bbox": [round(v, 1) for v in bbox],
        "det_w": int(round(bw)), "det_h": int(round(bh)),
        "bbox_area": int(round(bw * bh)),
        "tag_bbox": [int(v) for v in tag_abs],
        "tag_w": int(tag_abs[2] - tag_abs[0]), "tag_h": int(tag_abs[3] - tag_abs[1]),
        "tag_area": int(tag_area),
        "inside_ratio": round(float(inside), 4),
        "extent_l": ext_l, "extent_r": ext_r, "extent_t": ext_t, "extent_b": ext_b,
        "bbox_clips_tag": ";".join(clips) if clips else "",
        "sharpness": round(sharp, 2), "contrast": round(contrast, 2),
        "brightness": round(bright, 2),
        "near_frame_edge": near_edge,
        "crop_box": [cx1, cy1, cx2, cy2],
        "evidence_json": track["json_path"],
    }


def pct_norm(values: list[float], target: float) -> float:
    if not values:
        return 0.0
    lo, hi = np.percentile(values, 10), np.percentile(values, 90)
    if hi <= lo:
        return 0.5
    return float(np.clip((target - lo) / (hi - lo), 0.0, 1.0))


def score_frames(rows: list[dict]) -> None:
    """按身份内部分位数归一化清晰度/面积，综合评分；OCR 置信度只占小权重。"""
    by_ear = defaultdict(list)
    for r in rows:
        if r.get("usable"):
            by_ear[r["ear_id"]].append(r)
    for ear, items in by_ear.items():
        sharps = [r["sharpness"] for r in items]
        areas = [r["tag_area"] for r in items]
        for r in items:
            q_sharp = pct_norm(sharps, r["sharpness"])
            q_area = pct_norm(areas, r["tag_area"])
            score = 100.0 * (
                0.40 * q_sharp + 0.25 * q_area +
                0.10 * r["ocr_conf"] + 0.10 * r["det_conf"] +
                0.15 * r["track_consistency"])
            if r["inside_ratio"] < MIN_INSIDE_RATIO:
                score -= 10
            if r["tag_area"] < MIN_TAG_AREA:
                score -= 15
            if r["near_frame_edge"]:
                score -= 10
            r["score"] = round(float(np.clip(score, 0, 100)), 2)
            r["clear"] = (
                r["usable"] and r["ocr_digit"] == ear
                and r["ocr_conf"] >= OCR_CONF_CLEAR
                and r["det_conf"] >= DET_CONF_MIN
                and r["tag_area"] >= MIN_TAG_AREA
                and r["inside_ratio"] >= MIN_INSIDE_RATIO
                and r["score"] >= MIN_SCORE_CLEAR
            )


def select_representatives(rows: list[dict]) -> dict[str, list[dict]]:
    by_ear = defaultdict(list)
    for r in rows:
        if r.get("usable") and r.get("clear") is True:
            by_ear[r["ear_id"]].append(r)
    selected = {}
    for ear, items in by_ear.items():
        items.sort(key=lambda r: -r["score"])
        chosen, per_track = [], Counter()
        for r in items:
            if len(chosen) >= MAX_REP_FRAMES:
                break
            if per_track[r["track_id"]] >= MAX_PER_TRACK:
                continue
            if any(c["track_id"] == r["track_id"]
                   and abs(c["frame_idx"] - r["frame_idx"]) < MIN_REP_FRAME_GAP
                   for c in chosen):
                continue
            chosen.append(r)
            per_track[r["track_id"]] += 1
        # 若代表帧少于 3 个，放宽到该 Ear ID 的高分帧
        if len(chosen) < 3:
            for r in items:
                if r in chosen:
                    continue
                if any(c["frame_idx"] == r["frame_idx"] for c in chosen):
                    continue
                chosen.append(r)
                if len(chosen) >= 3:
                    break
        selected[ear] = chosen
    return selected


def save_evidence(reader: FrameReader, ear: str, r: dict) -> dict:
    frame = reader.read(r["frame_idx"])
    if frame is None:
        return {}
    H, W = frame.shape[:2]
    sid = f"926_{ear}_f{r['frame_idx']:05d}_t{r['track_id']:05d}"
    x1, y1, x2, y2 = r["bbox"]
    tx1, ty1, tx2, ty2 = r["tag_bbox"]
    cx1, cy1, cx2, cy2 = r["crop_box"]

    # 1) 原始全帧 + 检测框(红) + 耳标连通域框(黄)
    full = frame.copy()
    cv2.rectangle(full, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 4)
    cv2.rectangle(full, (int(tx1), int(ty1)), (int(tx2), int(ty2)), (0, 255, 255), 3)
    cv2.putText(full, f"{ear} t{r['track_id']} f{r['frame_idx']}", (24, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 4)
    frame_p = FRAMES / ear / f"{sid}_frame.jpg"
    frame_p.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(frame_p), full, [cv2.IMWRITE_JPEG_QUALITY, 90])

    # 2) 高分辨率耳标裁剪（原始分辨率 + 5 倍放大）
    crop = frame[cy1:cy2, cx1:cx2].copy()
    tag_p = TAGS / ear / f"{sid}_tag.png"
    tag_p.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(tag_p), crop)
    up = cv2.resize(crop, None, fx=5, fy=5, interpolation=cv2.INTER_LANCZOS4)
    up_p = TAGS / ear / f"{sid}_tag_x5.png"
    cv2.imwrite(str(up_p), up)
    # 3) 标注版放大裁剪
    ann = crop.copy()
    lx1, ly1 = int(x1) - cx1, int(y1) - cy1
    lx2, ly2 = int(x2) - cx1, int(y2) - cy1
    cv2.rectangle(ann, (lx1, ly1), (lx2, ly2), (0, 0, 255), 1)
    cv2.putText(ann, f"{r['ocr_digit']} {r['ocr_conf']:.2f}", (2, 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 0), 1)
    ann_up = cv2.resize(ann, None, fx=5, fy=5, interpolation=cv2.INTER_LANCZOS4)
    ann_p = TAGS / ear / f"{sid}_tag_annotated.png"
    cv2.imwrite(str(ann_p), ann_up)

    # 4) 连续帧裁剪对照（原始视频连续帧，同一区域）
    seq_offsets = [-4, -2, 0, 2, 4]
    tiles = []
    for off in seq_offsets:
        fr = reader.read(r["frame_idx"] + off)
        if fr is None:
            continue
        cc = fr[cy1:cy2, cx1:cx2]
        if cc.size == 0:
            continue
        cc = cv2.resize(cc, (max(1, (cx2 - cx1) * 3), max(1, (cy2 - cy1) * 3)),
                        interpolation=cv2.INTER_LANCZOS4)
        cv2.putText(cc, f"f{r['frame_idx'] + off}", (4, cc.shape[0] - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
        tiles.append(cc)
    seq_p = None
    if tiles:
        hh = max(t.shape[0] for t in tiles)
        tiles = [cv2.copyMakeBorder(t, 0, hh - t.shape[0], 0, 4,
                                    cv2.BORDER_CONSTANT, value=(40, 40, 40)) for t in tiles]
        sheet = np.hstack(tiles)
        seq_p = SEQ / ear / f"{sid}_sequence.jpg"
        seq_p.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(seq_p), sheet, [cv2.IMWRITE_JPEG_QUALITY, 92])

    return {
        "frame_path": str(frame_p.relative_to(OUT)),
        "tag_path": str(tag_p.relative_to(OUT)),
        "tag_x5_path": str(up_p.relative_to(OUT)),
        "tag_annotated_path": str(ann_p.relative_to(OUT)),
        "sequence_path": str(seq_p.relative_to(OUT)) if seq_p else "",
    }


def identity_decision(estats: dict) -> dict:
    tracks = estats["tracks"]
    clear = estats["clear_frames"]
    share = estats["vote_share"]
    conflict = estats["conflict_digit"]
    ok = (tracks >= MIN_TRACKS_CONFIRM and clear >= MIN_CLEAR_FRAMES
          and share >= VOTE_SHARE_MIN and not conflict)
    if ok:
        decision = "confirmed"
        reason = "多轨迹一致 + 多帧清晰一致 + 票型无强冲突"
    elif tracks < MIN_TRACKS_CONFIRM:
        decision = "uncertain"
        reason = f"独立耳标轨迹不足({tracks}<{MIN_TRACKS_CONFIRM})"
    elif clear < MIN_CLEAR_FRAMES:
        decision = "uncertain"
        reason = f"清晰一致帧不足({clear}<{MIN_CLEAR_FRAMES})"
    elif share < VOTE_SHARE_MIN:
        decision = "uncertain"
        reason = f"4位读数占比不足({share:.2f}<{VOTE_SHARE_MIN})"
    else:
        decision = "uncertain"
        reason = f"存在竞争读法 {conflict}"
    return {"decision": decision, "reason": reason}


def summarize(rows: list[dict], tracks: list[dict], gallery_ids: set[str]) -> tuple[list[dict], dict]:
    by_ear_tracks = defaultdict(list)
    for t in tracks:
        by_ear_tracks[t["ear_id"]].append(t)
    by_ear_rows = defaultdict(list)
    for r in rows:
        by_ear_rows[r["ear_id"]].append(r)

    summaries = []
    for ear in sorted(by_ear_rows):
        trs = by_ear_tracks[ear]
        items = by_ear_rows[ear]
        usable = [r for r in items if r.get("usable")]
        clear = [r for r in items if r.get("clear") is True]
        votes = Counter()
        for t in trs:
            for d, c in (t.get("votes") or {}).items():
                if len(d) == 4:
                    votes[d] += int(c)
        total = sum(votes.values())
        own = votes.get(ear, 0)
        share = own / total if total else 0.0
        other = [(d, c) for d, c in votes.most_common() if d != ear and len(d) == 4]
        conflict = ""
        if other:
            d0, c0 = other[0]
            if total and c0 >= 5 and c0 / total >= 0.25:
                conflict = f"{d0}({c0})"
        estats = {"tracks": len(trs), "clear_frames": len(clear),
                  "vote_share": share, "conflict_digit": conflict}
        dec = identity_decision(estats)
        summaries.append({
            "ear_id": ear,
            "in_925_gallery": ear in gallery_ids,
            "ear_tracks_total": len(trs),
            "ear_tracks_consistent": sum(1 for t in trs if t["consistency"] >= TRACK_CONSISTENCY_MIN),
            "frames_with_4digit": sum(len(t["four_digit_frames"]) for t in trs),
            "usable_frames": len(usable),
            "clear_frames": len(clear),
            "mean_track_consistency": round(float(np.mean([t["consistency"] for t in trs])), 4) if trs else 0.0,
            "vote_total_4digit": total,
            "vote_share": round(share, 4),
            "vote_distribution": json.dumps(dict(votes.most_common()), ensure_ascii=False),
            "competing_digit": conflict,
            "decision": dec["decision"],
            "decision_reason": dec["reason"],
            "representative_frames": "",
            "representative_tracks": "",
        })

    # 记录代表帧（在选择之后回填）
    return summaries, by_ear_rows


def near_miss_candidates(gallery_ids: set[str], confirmed: set[str]) -> list[dict]:
    rows = []
    for p in sorted(EID_DIR.glob("*/summary.json")):
        try:
            j = json.loads(p.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        eid = j.get("ear_id", "")
        if not eid or eid in confirmed:
            continue
        dist = j.get("digit_distribution", {})
        total = sum(dist.values()) or 0
        # 只列与已确认身份或 9_25 身份“形近”的候选
        related = []
        for cid in gallery_ids:
            if eid[:2] == cid[:2] or sum(a != b for a, b in zip(eid, cid)) <= 2:
                if abs(int(eid) - int(cid)) <= 60:
                    related.append(cid)
        if not related and int(j.get("num_tracks", 0)) < 3:
            continue
        rows.append({
            "candidate_id": eid,
            "related_gallery_ids": ",".join(sorted(related)) or "-",
            "num_tracks": j.get("num_tracks", 0),
            "frames_with_4digit": j.get("frames_with_4digit", 0),
            "primary_digit": j.get("primary_digit", ""),
            "vote_total": total,
            "digit_distribution": json.dumps(dist, ensure_ascii=False),
            "status": "uncertain",
            "reason": "不在 9_25 身份库或与已确认身份读数冲突，保持不确定，不强行合并",
        })
    return rows


def html_page(title: str, body: str, css_extra: str = "") -> str:
    return f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html.escape(title)}</title>
<style>
body{{font-family:-apple-system,"Segoe UI","Noto Sans SC",sans-serif;margin:0;background:#0f1115;color:#e6e6e6}}
header{{padding:20px 28px;background:#171a21;border-bottom:1px solid #2a2f3a;position:sticky;top:0;z-index:5}}
h1{{margin:0 0 6px;font-size:22px}} h2{{margin:26px 0 12px;font-size:18px;color:#fff}}
.sub{{color:#9aa4b2;font-size:13px}}
.wrap{{padding:22px 28px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(340px,1fr));gap:18px}}
.card{{background:#171a21;border:1px solid #2a2f3a;border-radius:10px;overflow:hidden}}
.card .head{{padding:12px 14px;border-bottom:1px solid #2a2f3a;display:flex;justify-content:space-between;align-items:center}}
.card .body{{padding:12px 14px}}
.badge{{font-size:12px;padding:3px 9px;border-radius:20px;font-weight:600}}
.ok{{background:#173a26;color:#5ee18b;border:1px solid #2f6b46}}
.warn{{background:#3a2f17;color:#e1c15e;border:1px solid #6b5a2f}}
.tagimg{{width:100%;border-radius:6px;background:#000;display:block}}
.mono{{font-family:ui-monospace,Menlo,Consolas,monospace}}
table{{border-collapse:collapse;width:100%;font-size:12.5px;background:#171a21}}
th,td{{border:1px solid #2a2f3a;padding:6px 8px;text-align:left;vertical-align:top}}
th{{background:#1d222c;color:#cfd6e0;position:sticky;top:0}}
tr:nth-child(even) td{{background:#14171d}}
a{{color:#6eb3ff;text-decoration:none}} a:hover{{text-decoration:underline}}
.small{{font-size:12px;color:#9aa4b2}}
.metric{{display:flex;gap:14px;flex-wrap:wrap;font-size:12.5px;color:#b8c0cc;margin-top:8px}}
.metric b{{color:#fff;font-weight:600}}
.warnbox{{background:#2a1d17;border:1px solid #6b462f;color:#e1b15e;padding:12px 16px;border-radius:8px;margin:14px 0}}
{css_extra}
</style></head><body>{body}</body></html>"""


def build_html(summaries: list[dict], reps: dict[str, list[dict]], near: list[dict],
               rows: list[dict]) -> None:
    confirmed = {s["ear_id"] for s in summaries if s["decision"] == "confirmed"}

    # ---- index ----
    cards = []
    for s in sorted(summaries, key=lambda x: (-(x["decision"] == "confirmed"), x["ear_id"])):
        ear = s["ear_id"]
        rep = reps.get(ear, [])
        img = ""
        if rep:
            img = f'<img class="tagimg" src="{html.escape(rep[0]["tag_x5_path"])}" alt="{ear}">'
        badge = ('<span class="badge ok">CONFIRMED</span>' if s["decision"] == "confirmed"
                 else '<span class="badge warn">UNCERTAIN</span>')
        cards.append(f"""
        <div class="card">
          <div class="head"><a href="{ear}.html"><b>Ear {ear}</b></a>{badge}</div>
          <div class="body">
            {img}
            <div class="metric"><span>耳标轨迹 <b>{s['ear_tracks_total']}</b></span>
              <span>清晰帧 <b>{s['clear_frames']}</b></span>
              <span>4位占比 <b>{s['vote_share']:.2f}</b></span>
              <span>代表帧 <b>{len(rep)}</b></span></div>
            <div class="small" style="margin-top:8px">代表帧最高分：{rep[0]['score'] if rep else '-'} ｜
              Track {rep[0]['track_id'] if rep else '-'} ｜ Frame {rep[0]['frame_idx'] if rep else '-'}</div>
            <div class="small" style="margin-top:6px">判定：{html.escape(s['decision_reason'])}</div>
          </div>
        </div>""")

    near_rows = "".join(
        f"<tr><td class='mono'>{html.escape(n['candidate_id'])}</td>"
        f"<td>{html.escape(str(n['related_gallery_ids']))}</td>"
        f"<td>{n['num_tracks']}</td><td>{n['frames_with_4digit']}</td>"
        f"<td class='mono'>{html.escape(n['digit_distribution'])}</td>"
        f"<td><span class='badge warn'>uncertain</span></td></tr>" for n in near)

    body = f"""
    <header>
      <h1>9_26 耳标身份登记 · 质量重建</h1>
      <div class="sub">只读复用旧 9_26 OCR/检测结果；从原始 2560×1440 帧重新裁剪耳标。
      生成时间 {datetime.now().strftime('%Y-%m-%d %H:%M')} ｜ 已确认 {len(confirmed)} 个 Ear ID</div>
    </header>
    <div class="wrap">
      <div class="warnbox">
        身份确认标准：≥{MIN_TRACKS_CONFIRM} 条独立耳标轨迹 + ≥{MIN_CLEAR_FRAMES} 帧清晰且读数一致 +
        4 位读数占比 ≥{VOTE_SHARE_MIN} + 无强竞争读法。OCR 置信度仅占评分 10%，不单独作为确认依据。
      </div>
      <h2>候选身份总览（按耳标读数聚合）</h2>
      <div class="grid">{''.join(cards)}</div>
      <h2>近似编号 / 非 9_25 库身份（保持 uncertain）</h2>
      <table><thead><tr><th>候选 ID</th><th>相关 9_25 身份</th><th>轨迹数</th>
        <th>4位读数帧</th><th>读法分布</th><th>状态</th></tr></thead>
        <tbody>{near_rows}</tbody></table>
      <p class="small">这些编号与已确认身份或 9_25 图库形近，但不在 9_25 身份库内，或与已确认读数冲突，
      因此保持 uncertain，未强行并入任何身份。</p>
    </div>"""
    (OUT / "index.html").write_text(html_page("9_26 耳标身份登记", body), encoding="utf-8")

    # ---- per identity ----
    by_ear_rows = defaultdict(list)
    for r in rows:
        by_ear_rows[r["ear_id"]].append(r)
    for s in summaries:
        ear = s["ear_id"]
        rep = reps.get(ear, [])
        tr = by_ear_rows[ear]

        # OCR 时间线（该身份所有 4 位读数，按帧排序）
        timeline = sorted([r for r in tr if r.get("usable")], key=lambda r: r["frame_idx"])
        tl_rows = "".join(
            f"<tr><td class='mono'>{r['frame_idx']}</td><td>{r['track_id']}</td>"
            f"<td class='mono'>{html.escape(r['ocr_digit'])}</td>"
            f"<td>{r['ocr_conf']:.3f}</td><td>{r['det_conf']:.3f}</td>"
            f"<td>{r['tag_area']}</td><td>{r['sharpness']:.0f}</td>"
            f"<td>{r['inside_ratio']:.2f}</td><td>{html.escape(r['bbox_clips_tag'] or '-')}</td>"
            f"<td>{r['score']}</td><td>{'✓' if r.get('clear') else ''}</td></tr>"
            for r in timeline)

        rep_cards = []
        for i, r in enumerate(rep, 1):
            seq_html = ""
            if r.get("sequence_path"):
                seq_html = (
                    '<img class="tagimg" style="margin-top:10px" src="'
                    + html.escape(r["sequence_path"])
                    + '" alt="sequence"><div class="small">连续帧裁剪对照（f-4 … f+4）</div>')
            rep_cards.append(f"""
            <div class="card">
              <div class="head"><b>代表帧 #{i}</b>
                <span class="badge {'ok' if r.get('clear') else 'warn'}">
                  {'CLEAR' if r.get('clear') else 'BACKUP'}</span></div>
              <div class="body">
                <a href="{html.escape(r['tag_x5_path'])}" target="_blank">
                  <img class="tagimg" src="{html.escape(r['tag_x5_path'])}" alt="tag"></a>
                <div class="metric">
                  <span>Track <b>{r['track_id']}</b></span>
                  <span>Frame <b>{r['frame_idx']}</b></span>
                  <span>OCR <b>{html.escape(r['ocr_digit'])}</b></span>
                  <span>conf <b>{r['ocr_conf']:.3f}</b></span>
                </div>
                <div class="metric">
                  <span>清晰度 <b>{r['sharpness']:.0f}</b></span>
                  <span>耳标像素 <b>{r['tag_area']}</b></span>
                  <span>综合分 <b>{r['score']}</b></span>
                  <span>框内占比 <b>{r['inside_ratio']:.2f}</b></span>
                </div>
                <div class="small" style="margin-top:6px">
                  检测框截断：{html.escape(r['bbox_clips_tag'] or '无')} ｜
                  <a href="{html.escape(r['frame_path'])}" target="_blank">原始全帧</a> ｜
                  <a href="{html.escape(r['tag_path'])}" target="_blank">原始分辨率裁剪</a>
                </div>
                {seq_html}
              </div>
            </div>""")

        verdict_cls = "ok" if s["decision"] == "confirmed" else "warn"
        body = f"""
        <header>
          <h1>Ear {ear} · 身份登记证据</h1>
          <div class="sub"><a href="index.html">← 返回总览</a> ｜
            判定 <span class="badge {verdict_cls}">{s['decision'].upper()}</span>
            ｜ {html.escape(s['decision_reason'])}</div>
        </header>
        <div class="wrap">
          <div class="metric">
            <span>耳标轨迹 <b>{s['ear_tracks_total']}</b>（一致 {s['ear_tracks_consistent']}）</span>
            <span>4位读数帧 <b>{s['frames_with_4digit']}</b></span>
            <span>清晰一致帧 <b>{s['clear_frames']}</b></span>
            <span>4位读数占比 <b>{s['vote_share']:.3f}</b></span>
            <span>竞争读法 <b>{html.escape(s['competing_digit'] or '无')}</b></span>
          </div>
          <div class="small" style="margin-top:8px">读法分布：<span class="mono">{html.escape(s['vote_distribution'])}</span></div>

          <h2>最清晰代表帧（从原始帧重新裁剪，5× 放大）</h2>
          <div class="grid">{''.join(rep_cards) if rep_cards else '<p>无可用代表帧</p>'}</div>

          <h2>逐帧读数时间线（点击可放大）</h2>
          <table><thead><tr><th>Frame</th><th>耳标 Track</th><th>OCR</th><th>OCR conf</th>
            <th>Det conf</th><th>耳标像素</th><th>清晰度</th><th>框内占比</th>
            <th>检测框截断</th><th>综合分</th><th>清晰一致</th></tr></thead>
            <tbody>{tl_rows}</tbody></table>
        </div>"""
        (OUT / f"{ear}.html").write_text(html_page(f"Ear {ear} 身份登记", body), encoding="utf-8")


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    for d in (FRAMES, TAGS, SEQ):
        d.mkdir(parents=True, exist_ok=True)

    gallery_ids = load_gallery_ids()
    tracks = load_tracks(gallery_ids)
    print(f"gallery ids: {sorted(gallery_ids)}")
    print(f"tracks matched to gallery ids: {len(tracks)}")

    reader = FrameReader(VIDEO)
    rows = []
    try:
        # 按身份聚合并按帧号排序，减少随机 seek 抖动
        for t in sorted(tracks, key=lambda x: (x["ear_id"], x["track_id"])):
            for f in t["frames"]:
                if not (f.get("ocr_digit") or "").strip():
                    continue
                r = analyze_frame(reader, t["ear_id"], t, f)
                if r is not None:
                    rows.append(r)
            print(f"  analyzed track {t['ear_id']}/t{t['track_id']} "
                  f"frames={len(t['frames'])}", flush=True)

        score_frames(rows)
        reps = select_representatives(rows)
        # 保存代表帧证据
        for ear, items in reps.items():
            for r in items:
                paths = save_evidence(reader, ear, r)
                r.update(paths)
        # 保存证据后再次写回 rows（代表帧路径回填到逐帧表）
    finally:
        reader.close()

    summaries, _ = summarize(rows, tracks, gallery_ids)
    for s in summaries:
        rep = reps.get(s["ear_id"], [])
        s["representative_frames"] = ",".join(str(r["frame_idx"]) for r in rep)
        s["representative_tracks"] = ",".join(str(r["track_id"]) for r in rep)

    confirmed = {s["ear_id"] for s in summaries if s["decision"] == "confirmed"}
    near = near_miss_candidates(gallery_ids, confirmed)

    # CSV 输出
    row_fields = [
        "ear_id", "track_id", "frame_idx", "usable", "ocr_digit", "ocr_conf", "det_conf",
        "track_consistency", "bbox", "det_w", "det_h", "tag_bbox", "tag_w", "tag_h",
        "tag_area", "inside_ratio", "extent_l", "extent_r", "extent_t", "extent_b",
        "bbox_clips_tag", "sharpness", "contrast", "brightness", "near_frame_edge",
        "score", "clear", "frame_path", "tag_path", "tag_x5_path",
        "tag_annotated_path", "sequence_path", "evidence_json", "reject_reason",
    ]
    write_csv(OUT / "ear_tag_frame_metrics.csv", rows, row_fields)

    summary_fields = [
        "ear_id", "in_925_gallery", "ear_tracks_total", "ear_tracks_consistent",
        "frames_with_4digit", "usable_frames", "clear_frames", "mean_track_consistency",
        "vote_total_4digit", "vote_share", "vote_distribution", "competing_digit",
        "decision", "decision_reason", "representative_frames", "representative_tracks",
    ]
    write_csv(OUT / "identity_summary.csv", summaries, summary_fields)

    near_fields = ["candidate_id", "related_gallery_ids", "num_tracks", "frames_with_4digit",
                   "primary_digit", "vote_total", "digit_distribution", "status", "reason"]
    write_csv(OUT / "uncertain_candidates.csv", near, near_fields)

    build_html(summaries, reps, near, rows)

    report = [
        "# 9_26 耳标身份登记质量重建报告",
        "",
        f"生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "## 数据来源（只读复用）",
        f"- 耳标检测/OCR：`{CAND}`",
        f"- 原始视频：`{VIDEO}`",
        f"- 9_25 身份库：`{GALLERY_TRAIN}`",
        "",
        "## 确认标准",
        f"- 独立耳标轨迹 ≥ {MIN_TRACKS_CONFIRM}",
        f"- 清晰且读数一致的帧 ≥ {MIN_CLEAR_FRAMES}（清晰度、耳标像素面积、框内占比、检测置信度综合判定）",
        f"- 该 Ear ID 在 4 位读数中占比 ≥ {VOTE_SHARE_MIN}",
        "- 无强竞争读法（其他读数 ≥5 票且 ≥25%）",
        "- OCR 置信度只占综合质量分 10%，不单独作为身份依据",
        "",
        "## 结果",
        "",
        "| Ear ID | 耳标轨迹 | 清晰帧 | 4位占比 | 判定 | 说明 |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for s in summaries:
        report.append(f"| {s['ear_id']} | {s['ear_tracks_total']} | {s['clear_frames']} | "
                      f"{s['vote_share']:.3f} | {s['decision']} | {s['decision_reason']} |")
    report += [
        "",
        "## 说明",
        "- 每个代表帧均从原始 2560×1440 视频帧重新裁剪，保存原始分辨率与 5× 放大版本。",
        "- 每个代表帧附带原始全帧（含检测框/耳标框）、连续帧裁剪对照、逐帧 OCR 读数。",
        "- 近似编号（如 0656/0678/0771 等）不在 9_25 身份库内或与已确认读数冲突，保持 uncertain。",
        "- 未修改 9_25 图库、Mask、特征与旧 9_26 OCR 结果。",
        "",
        "## 页面",
        "- `index.html`：候选身份总览",
        "- `<Ear ID>.html`：单身份证据页",
        "- `ear_tag_frame_metrics.csv`：逐帧质量与 OCR 指标",
        "- `identity_summary.csv`：身份汇总",
        "- `uncertain_candidates.csv`：近似编号不确定清单",
    ]
    (OUT / "registration_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")

    print("\n=== SUMMARY ===")
    for s in summaries:
        print(f"{s['ear_id']}: tracks={s['ear_tracks_total']} clear={s['clear_frames']} "
              f"share={s['vote_share']:.3f} -> {s['decision']} ({s['decision_reason']})")
    print(f"HTML: {OUT / 'index.html'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
