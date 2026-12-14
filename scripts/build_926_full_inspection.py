#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""9_26 全部耳标候选可视化检查页（只读复用，不重跑 OCR）。

覆盖 candidate_pool/9_26 中全部耳标轨迹（含 OCR 失败、身份不确定、绑定失败），
每条轨迹从原始 2560×1440 视频帧重新截取耳标证据，并关联已有身份登记与牛体图库结果。

输出：cow_ear_tag_detection/ear_id_candidates/9_26/full_inspection/
（耳标检查页统一归耳标项目管理；牛体图库仍只读引用 ReID 项目）
"""

from __future__ import annotations

import csv
import html
import json
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
import os as _os  # noqa: E402  (P2-5 env var override)
EAR_TAG = Path(_os.environ.get("COW_EAR_TAG_PROJECT_ROOT", "/data1/cow_multiview_new/cow_ear_tag_detection"))
CAND = EAR_TAG / "candidate_pool/9_26"
VIDEO = EAR_TAG / "raw_videos/9_26.mp4"
REG = EAR_TAG / "ear_id_candidates/9_26/identity_registration"
GAL = PROJECT / "data/cow_visual_gallery/9_26"
OUT = EAR_TAG / "ear_id_candidates/9_26/full_inspection"
IMGDIR = OUT / "tracks"

LIB15 = {"0659", "0675", "0696", "0699", "0700", "0716", "0745", "0770",
         "0780", "0795", "0819", "0827", "0842", "0915", "1006"}
YEL_LO, YEL_HI = (8, 30, 85), (50, 255, 255)


def read_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def load_confirmed() -> set[str]:
    p = REG / "identity_summary.csv"
    if not p.is_file():
        return set()
    return {r["ear_id"] for r in read_csv(p) if r["decision"] == "confirmed"}


def load_gallery() -> tuple[list[dict], dict]:
    p = GAL / "metadata.csv"
    rows = read_csv(p) if p.is_file() else []
    idx = defaultdict(list)
    for r in rows:
        try:
            idx[(r["ear_id"], int(r["ear_track_id"]))].append(r)
        except (ValueError, KeyError):
            continue
    return rows, idx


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


def tag_component(roi, det_local):
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, YEL_LO, YEL_HI)
    k = max(3, int(round(min(roi.shape[:2]) * 0.04)) | 1)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    if n <= 1:
        return None
    dx1, dy1, dx2, dy2 = det_local
    best, best_score = None, 0.0
    for i in range(1, n):
        x, y, w, h, area = (int(st[i, c]) for c in
                            (cv2.CC_STAT_LEFT, cv2.CC_STAT_TOP, cv2.CC_STAT_WIDTH,
                             cv2.CC_STAT_HEIGHT, cv2.CC_STAT_AREA))
        if area < 40:
            continue
        ix1, iy1 = max(x, dx1), max(y, dy1)
        ix2, iy2 = min(x + w, dx2), min(y + h, dy2)
        ov = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        score = ov / max(area, 1) + ov / max((dx2 - dx1) * (dy2 - dy1), 1)
        if score > best_score:
            best_score, best = score, (x, y, x + w, y + h, area, lab == i)
    return best


def pick_frames(track, gallery_idx, confirmed):
    """返回候选帧列表（优先 4 位 OCR 高置信度，其次检测置信度）。"""
    frames = track["frames"]
    if track["winner"] in confirmed:
        grows = gallery_idx.get((track["winner"], track["track_id"]), [])
        formal = [r for r in grows if r.get("status") == "formal"]
        picked_rows = formal + [r for r in grows if r.get("status") != "formal"]
        if picked_rows:
            fids = {int(r["frame_idx"]) for r in picked_rows}
            order = {int(r["frame_idx"]): i for i, r in enumerate(picked_rows)}
            frs = [f for f in frames if int(f["frame_idx"]) in fids]
            frs.sort(key=lambda f: order[int(f["frame_idx"])])
            if frs:
                return frs, picked_rows[0]
    four = [f for f in frames if len((f.get("ocr_digit") or "").strip()) == 4]
    four.sort(key=lambda f: (-float(f.get("ocr_conf") or 0), -float(f.get("det_conf") or 0)))
    if four:
        return four, None
    anyd = [f for f in frames if (f.get("ocr_digit") or "").strip()]
    anyd.sort(key=lambda f: (-float(f.get("ocr_conf") or 0), -float(f.get("det_conf") or 0)))
    if anyd:
        return anyd, None
    allf = sorted(frames, key=lambda f: -float(f.get("det_conf") or 0))
    return allf, None


def save_images(reader: Reader, track, frame, tid_dir: Path) -> dict | None:
    fidx = int(frame["frame_idx"])
    bbox = [float(v) for v in frame["bbox"]]
    img = reader.read(fidx)
    if img is None:
        return None
    H, W = img.shape[:2]
    x1, y1, x2, y2 = bbox
    bw, bh = x2 - x1, y2 - y1
    pad = int(max(14, 0.40 * max(bw, bh)))
    rx1, ry1 = max(0, int(x1) - pad), max(0, int(y1) - pad)
    rx2, ry2 = min(W, int(x2) + pad), min(H, int(y2) + pad)
    roi = img[ry1:ry2, rx1:rx2]
    if roi.size == 0:
        return None
    tc = tag_component(roi, (x1 - rx1, y1 - ry1, x2 - rx1, y2 - ry1))
    if tc:
        tx1, ty1, tx2, ty2, tag_area, comp = tc
        tag_abs = (rx1 + tx1, ry1 + ty1, rx1 + tx2, ry1 + ty2)
        inter = max(0, min(tag_abs[2], x2) - max(tag_abs[0], x1)) * \
                max(0, min(tag_abs[3], y2) - max(tag_abs[1], y1))
        ta = max(1, (tag_abs[2] - tag_abs[0]) * (tag_abs[3] - tag_abs[1]))
        inside = inter / ta
        clip = []
        tol = max(2, int(0.06 * max(bw, bh)))
        if x1 - tag_abs[0] > tol:
            clip.append("left")
        if tag_abs[2] - x2 > tol:
            clip.append("right")
        if y1 - tag_abs[1] > tol:
            clip.append("top")
        if tag_abs[3] - y2 > tol:
            clip.append("bottom")
        ux1, uy1 = min(x1, tag_abs[0]), min(y1, tag_abs[1])
        ux2, uy2 = max(x2, tag_abs[2]), max(y2, tag_abs[3])
        tag_draw = tag_abs
    else:
        tag_area, inside, clip = 0, 0.0, []
        ux1, uy1, ux2, uy2 = x1, y1, x2, y2
        tag_draw = None
    pad2 = max(10, 0.18 * max(ux2 - ux1, uy2 - uy1))
    cx1, cy1 = max(0, int(ux1 - pad2)), max(0, int(uy1 - pad2))
    cx2, cy2 = min(W, int(ux2 + pad2)), min(H, int(uy2 + pad2))
    crop = img[cy1:cy2, cx1:cx2].copy()
    if crop.size == 0:
        return None
    # 清晰度：归一化到 160×160，消除尺度差异
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    norm = cv2.resize(gray, (160, 160), interpolation=cv2.INTER_CUBIC)
    sharp = float(cv2.Laplacian(norm, cv2.CV_64F).var())
    contrast = float(gray.std())

    tid_dir.mkdir(parents=True, exist_ok=True)
    full = img.copy()
    cv2.rectangle(full, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 4)
    if tag_draw:
        cv2.rectangle(full, (int(tag_draw[0]), int(tag_draw[1])),
                      (int(tag_draw[2]), int(tag_draw[3])), (0, 255, 255), 3)
    cv2.putText(full, f"{track['winner'] or 'NO_OCR'} t{track['track_id']} f{fidx}",
                (24, 58), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 4)
    frame_p = tid_dir / "frame.jpg"
    crop_p = tid_dir / "crop.png"
    x5_p = tid_dir / "crop_x5.png"
    cv2.imwrite(str(frame_p), full, [cv2.IMWRITE_JPEG_QUALITY, 82])
    cv2.imwrite(str(crop_p), crop)
    cv2.imwrite(str(x5_p), cv2.resize(crop, None, fx=5, fy=5, interpolation=cv2.INTER_LANCZOS4))
    return {"frame_idx": fidx, "tag_area": int(tag_area), "inside": round(inside, 3),
            "clip": ";".join(clip), "sharpness": round(sharp, 1),
            "contrast": round(contrast, 1), "frame_path": "tracks/" + tid_dir.name + "/frame.jpg",
            "crop_path": "tracks/" + tid_dir.name + "/crop.png",
            "x5_path": "tracks/" + tid_dir.name + "/crop_x5.png"}


def build_stats(tracks, gallery_rows, confirmed):
    by_id = defaultdict(lambda: {"tracks": 0, "four": 0, "hc": 0, "clear": 0})
    for t in tracks:
        w = t["winner"]
        if not w:
            continue
        by_id[w]["tracks"] += 1
        by_id[w]["four"] += t["n4"]
        by_id[w]["hc"] += t["hc"]
        by_id[w]["clear"] += sum(
            1 for f in t["frames"]
            if f.get("ocr_digit") == w and len(w) == 4
            and float(f.get("ocr_conf") or 0) >= 0.85
            and float(f.get("det_conf") or 0) >= 0.45
            and float(f.get("area_px") or 0) >= 300)
    gal = Counter()
    for r in gallery_rows:
        gal[(r["ear_id"], r["status"])] += 1
    for w in by_id:
        by_id[w]["gallery_formal"] = gal.get((w, "formal"), 0)
        by_id[w]["gallery_uncertain"] = gal.get((w, "uncertain"), 0)
        by_id[w]["confirmed"] = w in confirmed
    return by_id


def html_page(title, body, extra_css=""):
    return f"""<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{html.escape(title)}</title>
<style>
*{{box-sizing:border-box}}
body{{margin:0;background:#0e1014;color:#e6e8ec;font-family:-apple-system,"Segoe UI","Noto Sans SC",sans-serif}}
header{{position:sticky;top:0;z-index:10;background:#161a21;border-bottom:1px solid #2a303a;padding:14px 24px}}
h1{{margin:0 0 4px;font-size:21px}} h2{{font-size:17px;margin:26px 0 12px}}
.sub{{color:#98a2b3;font-size:12.5px}}
.wrap{{padding:18px 24px 60px}}
.stats{{display:grid;grid-template-columns:repeat(auto-fill,minmax(160px,1fr));gap:10px;margin:14px 0}}
.stat{{background:#171b22;border:1px solid #2a303a;border-radius:9px;padding:12px 14px}}
.stat b{{display:block;font-size:23px;color:#fff}} .stat span{{font-size:12px;color:#98a2b3}}
.filters{{display:flex;gap:8px;flex-wrap:wrap;margin:16px 0 6px;position:sticky;top:64px;z-index:9;background:#0e1014;padding:8px 0}}
.filters button{{background:#1b212a;color:#c8d0db;border:1px solid #303845;padding:6px 12px;border-radius:20px;cursor:pointer;font-size:12.5px}}
.filters button.active{{background:#2457a6;border-color:#3a74d0;color:#fff}}
.filters input{{background:#1b212a;border:1px solid #303845;color:#dbe2ea;padding:6px 10px;border-radius:6px;min-width:220px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(430px,1fr));gap:14px;margin-top:12px}}
.card{{background:#171b22;border:1px solid #2a303a;border-radius:10px;overflow:hidden}}
.card .top{{padding:9px 12px;border-bottom:1px solid #2a303a;display:flex;justify-content:space-between;align-items:center;gap:8px}}
.card .body{{padding:10px 12px}}
.tag{{font-size:11px;padding:2px 8px;border-radius:12px;font-weight:600;white-space:nowrap}}
.ok{{background:#12351f;color:#61dd8b;border:1px solid #2c6a42}}
.warn{{background:#3a2e15;color:#e6c25f;border:1px solid #6d5827}}
.bad{{background:#3a1717;color:#ee7b7b;border:1px solid #733030}}
.info{{background:#152c44;color:#74b6f5;border:1px solid #2f5b82}}
.mono{{font-family:ui-monospace,Menlo,Consolas,monospace}}
img.thumb{{width:100%;border-radius:6px;background:#000;display:block;cursor:zoom-in}}
.row{{display:flex;gap:10px;margin-top:8px;align-items:flex-start}}
.row .crop{{flex:1;min-width:0}} .row img{{width:100%;border-radius:5px;background:#000}}
.kv{{display:flex;flex-wrap:wrap;gap:10px;font-size:12px;color:#aab4c2;margin-top:7px}}
.kv b{{color:#fff;font-weight:600}}
table{{border-collapse:collapse;width:100%;font-size:12px;background:#171b22}}
th,td{{border:1px solid #2a303a;padding:5px 7px;text-align:left}}
th{{background:#1d232c;position:sticky;top:0;color:#cfd6e0}}
tr:nth-child(even) td{{background:#141820}}
a{{color:#6eb3ff;text-decoration:none}} a:hover{{text-decoration:underline}}
.hidden{{display:none!important}}
{extra_css}
</style></head><body>{body}</body></html>"""


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    IMGDIR.mkdir(parents=True, exist_ok=True)
    confirmed = load_confirmed()
    gallery_rows, gallery_idx = load_gallery()

    tracks = []
    for p in sorted(CAND.glob("track_*/ocr_results.json")):
        try:
            j = json.loads(p.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        frames = j.get("all_frames", [])
        digits = [f for f in frames if (f.get("ocr_digit") or "").strip()]
        four = [f for f in digits if len(f["ocr_digit"]) == 4]
        winner = (j.get("vote_winner") or "").strip()
        hc = sum(1 for f in four
                 if f["ocr_digit"] == winner
                 and float(f.get("ocr_conf") or 0) >= 0.85
                 and float(f.get("det_conf") or 0) >= 0.45)
        cons = (sum(1 for f in four if f["ocr_digit"] == winner) / len(four)) if four else 0.0
        tracks.append({
            "track_id": int(j["track_id"]), "winner": winner, "frames": frames,
            "n_frames": len(frames), "n_digit": len(digits), "n4": len(four),
            "hc": hc, "consistency": cons,
            "vote_dist": j.get("vote_distribution", {}),
            "json_path": str(p),
        })

    by_id = build_stats(tracks, gallery_rows, confirmed)

    reader = Reader()
    records = []
    try:
        for n, t in enumerate(tracks, 1):
            tid_dir = IMGDIR / f"track_{t['track_id']:05d}"
            cand_frames, grow = pick_frames(t, gallery_idx, confirmed)
            shot = None
            used = None
            for f in cand_frames[:5]:
                shot = save_images(reader, t, f, tid_dir)
                if shot is not None:
                    used = f
                    break
            w = t["winner"]
            if w in confirmed:
                cat = "confirmed"
            elif t["n_digit"] > 0:
                cat = "ocr_unconfirmed"
            else:
                cat = "ocr_failed"
            if shot is None:
                records.append({"track": t, "shot": None, "used": None, "grow": grow,
                                "cat": cat, "low": True, "bound": ""})
                continue
            low = (shot["tag_area"] < 250 or shot["sharpness"] < 30
                   or float(used.get("det_conf") or 0) < 0.50)
            records.append({
                "track": t, "shot": shot, "used": used, "grow": grow,
                "cat": cat, "low": low,
                "bound": (grow.get("status") if grow else ""),
            })
            if n % 50 == 0:
                print(f"  saved {n}/{len(tracks)}", flush=True)
    finally:
        reader.close()

    # ---------------- stats ----------------
    total = len(tracks)
    n_4 = sum(1 for t in tracks if t["n4"] > 0)
    n_digit = sum(1 for t in tracks if t["n_digit"] > 0)
    n_fail = total - n_digit
    ids_4 = {t["winner"] for t in tracks if len(t["winner"]) == 4}
    lib_tracks = sum(1 for t in tracks if t["winner"] in LIB15)
    lib_ids = sorted({t["winner"] for t in tracks if t["winner"] in LIB15})
    multi_conf = sorted(w for w, s in by_id.items()
                        if s["tracks"] >= 2 and s["hc"] >= 3)
    clear_unc = [r for r in gallery_rows
                 if r.get("ear_is_clear") == "True" and r.get("status") != "formal"]
    clear_unc_reason = Counter(r["quality_reason"] for r in clear_unc)
    dedup = clear_unc_reason.get("duplicate_frame", 0)
    real_fail = len(clear_unc) - dedup
    formal = sum(1 for r in gallery_rows if r.get("status") == "formal")

    # ---------------- HTML ----------------
    stats_cards = [
        ("耳标候选轨迹", total), ("有 OCR 读数", n_digit), ("读出四位编号", n_4),
        ("OCR 失败", n_fail), ("四位编号种数", len(ids_4)),
        ("属于 15 身份库", f"{lib_tracks} 条 / {len(lib_ids)} 个 ID"),
        ("多轨迹多帧可确认", len(multi_conf)), ("正式确认身份", len(confirmed)),
        ("成功绑定牛体样本", formal), ("清晰但未入图库", real_fail),
    ]
    cards_html = "".join(
        f'<div class="stat"><b>{html.escape(str(v))}</b><span>{html.escape(k)}</span></div>'
        for k, v in stats_cards)

    rows_id = []
    for w in sorted(by_id, key=lambda x: (-by_id[x]["tracks"], x)):
        s = by_id[w]
        rows_id.append(
            f"<tr><td class='mono'>{w}</td><td>{'是' if w in LIB15 else '否'}</td>"
            f"<td>{s['tracks']}</td><td>{s['four']}</td><td>{s['hc']}</td>"
            f"<td>{s['clear']}</td><td>{'✓' if s['confirmed'] else ''}</td>"
            f"<td>{s['gallery_formal']}</td><td>{s['gallery_uncertain']}</td></tr>")
    id_table = ("<table><thead><tr><th>Ear ID</th><th>属于15库</th><th>耳标轨迹</th>"
                "<th>四位读数帧</th><th>高置信帧</th><th>清晰耳标图</th><th>已确认</th>"
                "<th>图库formal</th><th>图库uncertain</th></tr></thead><tbody>"
                + "".join(rows_id) + "</tbody></table>")

    # per-track cards
    card_html = []
    for r in records:
        t = r["track"]
        w = t["winner"] or "无读数"
        cat = r["cat"]
        cat_label = {"confirmed": "身份已确认", "ocr_unconfirmed": "OCR未确认",
                     "ocr_failed": "OCR失败"}[cat]
        cls = {"confirmed": "ok", "ocr_unconfirmed": "warn", "ocr_failed": "bad"}[cat]
        if r["shot"] is None:
            card_html.append(
                f"<div class='card' data-cat='{cat}{' low' if r['low'] else ''}' "
                f"data-key='{w} {t['track_id']}'><div class='top'><b>{w}</b>"
                f"<span class='tag bad'>无法读取帧</span></div>"
                f"<div class='body small'>Track {t['track_id']}，原始帧读取失败</div></div>")
            continue
        s = r["shot"]
        used = r["used"]
        binds = []
        grows = gallery_idx.get((w, t["track_id"]), [])
        if grows:
            nf = sum(1 for x in grows if x.get("status") == "formal")
            nu = sum(1 for x in grows if x.get("status") != "formal")
            binds.append(f"牛体关联 formal={nf} / uncertain={nu}")
            if r["grow"]:
                binds.append(f"代表帧: {r['grow'].get('status')}"
                             f"（{r['grow'].get('quality_reason') or 'OK'}）")
        else:
            binds.append("身份未确认，未进入牛体关联" if w not in confirmed else "无该轨道绑定记录")
        early = []
        if r["low"]:
            early.append("裁剪偏小/模糊")
        if s["clip"]:
            early.append(f"检测框截断:{s['clip']}")
        if s["inside"] < 0.6:
            early.append(f"耳标在框内{s['inside']:.0%}")
        badge_extra = ("<span class='tag warn'>低质量</span>" if r["low"] else "")
        overlay = ""
        if r["grow"] and r["grow"].get("overlay_path"):
            overlay = (f"<div class='small' style='margin-top:6px'>"
                       f"<a href='../../../../cow_cross_time_reid/data/cow_visual_gallery/9_26/{html.escape(r['grow']['overlay_path'])}' "
                       f"target='_blank'>查看牛体 Mask 叠加</a> ｜ "
                       f"<a href='../../../../cow_cross_time_reid/data/cow_visual_gallery/9_26/{html.escape(r['grow']['original_path'])}' "
                       f"target='_blank'>牛体裁剪</a></div>")
        card_html.append(f"""
        <div class="card" data-cat="{cat}{' low' if r['low'] else ''}{' bound' if r['bound']=='formal' else ''}{' unbound' if r['bound'] and r['bound']!='formal' else ''}" data-key="{html.escape(w)} {t['track_id']}">
          <div class="top"><b class="mono">Ear {html.escape(w)}</b>
            <span><span class="tag {cls}">{cat_label}</span> {badge_extra}</span></div>
          <div class="body">
            <a href="{s['frame_path']}" target="_blank"><img class="thumb" loading="lazy" src="{s['frame_path']}" alt="frame"></a>
            <div class="row">
              <div class="crop"><a href="{s['crop_path']}" target="_blank"><img loading="lazy" src="{s['crop_path']}" alt="crop"></a></div>
              <div class="crop"><a href="{s['x5_path']}" target="_blank"><img loading="lazy" src="{s['x5_path']}" alt="crop x5"></a></div>
            </div>
            <div class="kv"><span>Track <b>{t['track_id']}</b></span>
              <span>Frame <b>{s['frame_idx']}</b></span>
              <span>OCR <b>{html.escape(used.get('ocr_digit') or '—')}</b> conf <b>{float(used.get('ocr_conf') or 0):.3f}</b></span>
              <span>Det conf <b>{float(used.get('det_conf') or 0):.3f}</b></span></div>
            <div class="kv"><span>轨迹帧 <b>{t['n_frames']}</b></span>
              <span>四位帧 <b>{t['n4']}</b></span><span>高置信帧 <b>{t['hc']}</b></span>
              <span>一致率 <b>{t['consistency']:.2f}</b></span></div>
            <div class="kv"><span>耳标像素 <b>{s['tag_area']}</b></span>
              <span>清晰度 <b>{s['sharpness']:.0f}</b></span>
              <span>对比度 <b>{s['contrast']:.0f}</b></span>
              <span>框内 <b>{s['inside']:.0%}</b></span></div>
            <div class="kv" style="color:#c2cad6"><span>{html.escape('；'.join(binds))}</span></div>
            <div class="kv" style="color:#8f9aaa"><span>读法分布 <span class="mono">{html.escape(json.dumps(t['vote_dist'], ensure_ascii=False))}</span></span></div>
            {('<div class="kv" style="color:#e6a25f"><span>问题：' + html.escape('；'.join(early)) + '</span></div>') if early else ''}
            {overlay}
          </div>
        </div>""")

    # 牛体绑定逐帧明细（4 个已确认身份）
    bind_rows = []
    for r in sorted(gallery_rows, key=lambda x: (x["ear_id"], int(x["frame_idx"]))):
        base = "../../../../cow_cross_time_reid/data/cow_visual_gallery/9_26/"
        st = r.get("status", "")
        cls = "ok" if st == "formal" else "warn"
        bind_rows.append(f"""
        <tr>
          <td class="mono">{r['ear_id']}</td><td>{r['ear_track_id']}</td>
          <td>{r['frame_idx']}</td><td>{float(r['ear_ocr_conf']):.3f}</td>
          <td>{'✓' if r.get('ear_is_clear') == 'True' else ''}</td>
          <td><span class="tag {cls}">{st}</span></td>
          <td>{html.escape(r.get('quality_reason') or 'OK')}</td>
          <td>{r.get('binding', '')}</td><td>{r.get('cow_track_id', '')}</td>
          <td>{r.get('ear_center_to_mask', '')}</td><td>{r.get('ear_mask_overlap', '')}</td>
          <td>{r.get('quality_score', '')}</td>
          <td><a href="{base}{html.escape(r['ear_tag_path'])}" target="_blank">
            <img loading="lazy" src="{base}{html.escape(r['ear_tag_path'])}" style="width:90px;border-radius:4px" alt="tag"></a>
            <a href="{base}{html.escape(r['overlay_path'])}" target="_blank">
            <img loading="lazy" src="{base}{html.escape(r['overlay_path'])}" style="width:90px;border-radius:4px" alt="mask"></a></td>
          <td><a href="{base}{html.escape(r['frame_path'])}" target="_blank">全帧</a> ｜
              <a href="{base}{html.escape(r['original_path'])}" target="_blank">牛体</a> ｜
              <a href="{base}{html.escape(r['mask_path'])}" target="_blank">Mask</a></td>
        </tr>""")
    bind_table = ("<table><thead><tr><th>Ear ID</th><th>耳标Track</th><th>Frame</th>"
                  "<th>OCR conf</th><th>清晰</th><th>状态</th><th>原因</th><th>绑定</th>"
                  "<th>牛体Track</th><th>耳标到mask(px)</th><th>耳标-mask重叠</th>"
                  "<th>质量分</th><th>耳标/牛体Mask</th><th>查看</th></tr></thead><tbody>"
                  + "".join(bind_rows) + "</tbody></table>")

    body = f"""
    <header><h1>9_26 全部耳标候选检查</h1>
      <div class="sub">覆盖 candidate_pool/9_26 全部轨迹，含 OCR 失败、身份不确定、牛体绑定失败。
      生成 {datetime.now().strftime('%Y-%m-%d %H:%M')} ｜ 只读复用旧 OCR，未重跑视频 OCR</div></header>
    <div class="wrap">
      <div class="stats">{cards_html}</div>
      <h2>按 Ear ID 汇总（全部 4 位读数）</h2>
      {id_table}
      <h2>牛体绑定逐帧结果（4 个已确认身份，{len(gallery_rows)} 帧）</h2>
      <p class="sub">formal = 进入 9_26 图库；uncertain = 耳标清晰但牛体绑定/Mask/去重未通过。
      可在此直接查看每帧的耳标放大图与牛体 Mask 叠加。</p>
      {bind_table}
      <h2>候选轨迹明细（{total} 条）</h2>
      <div class="filters">
        <button class="active" data-f="all">全部 {total}</button>
        <button data-f="confirmed">身份已确认</button>
        <button data-f="ocr_unconfirmed">OCR 未确认</button>
        <button data-f="ocr_failed">OCR 失败</button>
        <button data-f="low">低质量/不完整</button>
        <button data-f="bound">已绑定牛体</button>
        <button data-f="unbound">未绑定牛体</button>
        <input id="q" placeholder="搜索 Ear ID / Track ID">
      </div>
      <div class="grid" id="grid">{''.join(card_html)}</div>
    </div>
    <script>
    const btns=[...document.querySelectorAll('.filters button')];
    const cards=[...document.querySelectorAll('#grid .card')];
    const q=document.getElementById('q');
    let cur='all';
    function apply(){{
      const k=q.value.trim().toLowerCase();
      cards.forEach(c=>{{
        const cats=c.dataset.cat.split(' ');
        const okF=(cur==='all')||cats.includes(cur);
        const okQ=!k||c.dataset.key.toLowerCase().includes(k);
        c.classList.toggle('hidden',!(okF&&okQ));
      }});
    }}
    btns.forEach(b=>b.onclick=()=>{{btns.forEach(x=>x.classList.remove('active'));b.classList.add('active');cur=b.dataset.f;apply();}});
    q.oninput=apply;
    </script>"""
    (OUT / "index.html").write_text(html_page("9_26 全部耳标候选检查", body), encoding="utf-8")

    stats = {
        "generated": datetime.now().isoformat(timespec="seconds"),
        "total_tracks": total, "tracks_with_digits": n_digit, "tracks_with_4digit": n_4,
        "tracks_ocr_failed": n_fail, "unique_4digit_ids": len(ids_4),
        "tracks_in_15_library": lib_tracks, "ids_in_15_library": lib_ids,
        "identities_multi_track_3hc": multi_conf,
        "confirmed_ids": sorted(confirmed),
        "gallery_formal": formal,
        "clear_frames_not_in_gallery": len(clear_unc),
        "clear_frames_dedup": dedup,
        "clear_frames_binding_failures": real_fail,
        "clear_failure_reasons": dict(clear_unc_reason),
        "per_id": by_id,
    }
    (OUT / "inspection_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in stats.items() if k != "per_id"}, ensure_ascii=False, indent=2))
    print(f"HTML: {OUT / 'index.html'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
