#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""弱 ID 人工身份核验材料生成（只读，不改任何标签/图库/特征/metadata）。

输出：
reports/gallery_quality/9_25_expanded/identity_adjudication/
    index.html                 总览（按 Ear ID 分类）
    0827_vs_0795.html          0827 ↔ 0795 相互混淆样本
    weak_ids.html              0696/0745/0716/0699/0675 重点样本
    adjudication_template.csv  人工核验记录表
    assets/images/             页面内直接展示的图片副本/叠加图

复用 phase_e_evaluation/01_evaluate_expanded_9_25.py 的样本加载与 Track-disjoint 1-NN 结果。
"""

from __future__ import annotations

import csv
import importlib.util
import shutil
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

_BASE_PATH = (
    Path(__file__).resolve().parent.parent
    / "phase_e_evaluation"
    / "01_evaluate_expanded_9_25.py"
)
_base_spec = importlib.util.spec_from_file_location("evaluate_expanded_9_25", _BASE_PATH)
base = importlib.util.module_from_spec(_base_spec)  # type: ignore[arg-type]
_base_spec.loader.exec_module(base)  # type: ignore[union-attr]

PROJECT = Path(__file__).resolve().parents[1]
GALLERY = PROJECT / "data/cow_visual_gallery/9_25_expanded"
QUALITY = PROJECT / "reports/gallery_quality/9_25_expanded/gallery_quality_summary.csv"
EVIDENCE = PROJECT / "data/ear_tag_evidence/9_25_expanded/selected_frames.csv"
BINDING = PROJECT / "reports/gallery_quality/9_25_expanded/final_gallery/binding_overview"
OUT = PROJECT / "reports/gallery_quality/9_25_expanded/identity_adjudication"
IMG = OUT / "assets/images"

PAIR = ["0827", "0795"]
WEAK = ["0696", "0745", "0716", "0699", "0675"]
TARGETS = PAIR + WEAK
ADJACENT = 25

STATUS_ORDER = ["ocr_match", "ocr_weak", "ocr_mismatch", "ocr_missing",
                "missing_bbox", "missing_frame_row", "frame_missing"]


def read_csv(path: Path) -> list[dict]:
    return base.read_csv(path)


def parse_bbox(text: str):
    try:
        vals = [float(x) for x in str(text).replace("[", "").replace("]", "").split(",")]
        if len(vals) == 4:
            return [int(round(v)) for v in vals]
    except (TypeError, ValueError):
        pass
    return None


def load_metadata() -> dict[str, dict]:
    meta = {}
    for ear in TARGETS:
        for r in read_csv(GALLERY / ear / "metadata.csv"):
            meta[r["sample_id"]] = r
    return meta


def load_quality() -> dict[str, dict]:
    return {r["sample_id"]: r for r in read_csv(QUALITY)}


def load_evidence() -> dict[tuple, dict]:
    ev = {}
    for r in read_csv(EVIDENCE):
        try:
            frame = str(int(float(r.get("frame_idx", ""))))
        except ValueError:
            frame = str(r.get("frame_idx", ""))
        ev[(r.get("ear_id", ""), r.get("track_id", ""), frame)] = r
    return ev


def resolve_full_frame(meta_row: dict, ev_row: dict | None) -> Path | None:
    candidates = [meta_row.get("full_frame_path", "")]
    if ev_row:
        candidates.append(ev_row.get("full_frame_path", ""))
    ear = meta_row["ear_id"]
    track = meta_row["track_id"]
    frame = int(float(meta_row["frame_idx"]))
    candidates.append(str(PROJECT / "data/ear_tag_evidence/9_25_expanded/full_frames" / f"f{frame}.jpg"))
    candidates.append(str(PROJECT / "outputs/m1_3_phase_a_frame_collection/full_frames" / ear /
                          f"{ear}_f{frame}_{track}.jpg"))
    for c in candidates:
        if c and Path(c).is_file():
            return Path(c)
    return None


def rgb(path: Path):
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        return None
    if img.ndim == 3 and img.shape[2] == 4:
        alpha = img[:, :, 3:4].astype(np.float32) / 255.0
        img = (img[:, :, :3].astype(np.float32) * alpha + 255.0 * (1 - alpha)).astype(np.uint8)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    else:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img


def save_square(img: np.ndarray, path: Path, box: int) -> None:
    """等比缩放到长边 <= box 后保存（保证页面不加载超大图）。"""
    h, w = img.shape[:2]
    scale = min(1.0, box / max(h, w))
    if scale < 1.0:
        img = cv2.resize(img, (max(1, int(w * scale)), max(1, int(h * scale))),
                         interpolation=cv2.INTER_AREA)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img).save(path, quality=88)


def build_sample_images(sid: str, meta_row: dict, ev_row: dict | None) -> dict:
    ear = meta_row["ear_id"]
    frame = int(float(meta_row["frame_idx"]))
    track = meta_row["track_id"]
    out = {"frame": None, "original": None, "masked": None, "mask_overlay": None,
           "ear": None, "binding": None, "frame_path": None, "bbox": None}

    bbox = parse_bbox(meta_row.get("ear_bbox", ""))
    if not bbox and ev_row:
        bbox = parse_bbox(ev_row.get("detection_bbox", ""))
    out["bbox"] = bbox

    full = resolve_full_frame(meta_row, ev_row)
    if full is not None:
        out["frame_path"] = str(full)
        img = rgb(full)
        if img is not None:
            canvas = Image.fromarray(img)
            if bbox:
                d = ImageDraw.Draw(canvas)
                pad = 8
                d.rectangle([bbox[0] - pad, bbox[1] - pad, bbox[2] + pad, bbox[3] + pad],
                            outline=(255, 40, 40), width=6)
                label = f"Ear bbox {bbox[0]},{bbox[1]}-{bbox[2]},{bbox[3]}"
                f12 = base.font(22, True)
                tw = int(d.textlength(label, font=f12))
                d.rectangle([bbox[0] - pad, bbox[1] - pad - 30,
                             bbox[0] - pad + tw + 10, bbox[1] - pad],
                            fill=(255, 40, 40))
                d.text((bbox[0] - pad + 5, bbox[1] - pad - 28), label,
                       fill=(255, 255, 255), font=f12)
            marked = np.array(canvas)
            p = IMG / f"{sid}_frame.jpg"
            save_square(marked, p, 1100)
            out["frame"] = p.name
            # 耳标区域放大
            if bbox:
                x1, y1, x2, y2 = bbox
                pad = 14
                x1, y1 = max(0, x1 - pad), max(0, y1 - pad)
                x2, y2 = min(img.shape[1], x2 + pad), min(img.shape[0], y2 + pad)
                if x2 - x1 >= 8 and y2 - y1 >= 8:
                    crop = img[y1:y2, x1:x2]
                    crop = cv2.resize(crop, (crop.shape[1] * 6, crop.shape[0] * 6),
                                      interpolation=cv2.INTER_CUBIC)
                    p = IMG / f"{sid}_ear.jpg"
                    save_square(crop, p, 360)
                    out["ear"] = p.name

    orig_path = GALLERY / ear / "original_crops" / f"{sid}.jpg"
    masked_path = GALLERY / ear / "masked_crops" / f"{sid}.png"
    mask_path = GALLERY / ear / "masks" / f"{sid}.png"

    orig = rgb(orig_path) if orig_path.is_file() else None
    if orig is not None:
        p = IMG / f"{sid}_original.jpg"
        save_square(orig, p, 420)
        out["original"] = p.name
    if masked_path.is_file():
        p = IMG / f"{sid}_masked.png"
        save_square(rgb(masked_path), p, 420)
        out["masked"] = p.name
    if orig is not None and mask_path.is_file():
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask is not None:
            if mask.shape[:2] != orig.shape[:2]:
                mask = cv2.resize(mask, (orig.shape[1], orig.shape[0]),
                                  interpolation=cv2.INTER_NEAREST)
            m = mask > 127
            overlay = orig.copy()
            red = np.zeros_like(orig)
            red[:, :] = (220, 40, 40)
            overlay[m] = (0.42 * orig[m] + 0.58 * red[m]).astype(np.uint8)
            p = IMG / f"{sid}_maskoverlay.jpg"
            save_square(overlay, p, 420)
            out["mask_overlay"] = p.name

    bind = BINDING / ear / f"{sid}.jpg"
    if bind.is_file():
        dst = IMG / f"{sid}_binding.jpg"
        shutil.copyfile(bind, dst)
        out["binding"] = dst.name
    return out


def evidence_status(meta_row: dict, ev_row: dict | None) -> tuple[str, str]:
    ear = meta_row["ear_id"]
    ocr = (meta_row.get("ocr_text") or "").strip()
    try:
        conf = float(meta_row.get("ocr_conf") or 0)
    except ValueError:
        conf = 0.0
    bbox = parse_bbox(meta_row.get("ear_bbox", ""))
    full_ok = resolve_full_frame(meta_row, ev_row) is not None

    if not full_ok:
        return "frame_missing", "原始帧文件不存在"
    if ev_row is None:
        detail = f"selected_frames 无该帧记录；metadata OCR={ocr or '空'} conf={conf:.3f}"
        if not ocr:
            return "ocr_missing", detail
        if ocr == ear:
            return ("ocr_weak" if conf < 0.9 else "ocr_match"), detail
        return "ocr_mismatch", detail
    if not bbox:
        return "missing_bbox", "耳标检测框缺失"
    if not ocr:
        return "ocr_missing", "OCR 文本为空"
    if ocr != ear:
        return "ocr_mismatch", f"OCR={ocr} 与 Ear ID {ear} 不一致（conf={conf:.3f}）"
    if conf < 0.9:
        return "ocr_weak", f"OCR={ocr} 与 Ear ID 一致但置信度偏低（conf={conf:.3f}）"
    return "ocr_match", f"OCR={ocr} conf={conf:.3f}，bbox={bbox}"


def fallback_prediction(sid: str, pool: list[dict]):
    q = next((s for s in pool if s["sid"] == sid), None)
    if q is None:
        return None
    scored = []
    for g in pool:
        if g["sid"] == sid or g["track"] == q["track"]:
            continue
        if abs(g["frame"] - q["frame"]) <= ADJACENT:
            continue
        if g["dup"] == q["dup"]:
            continue
        scored.append((base.cosine(q["vec"], g["vec"]), g))
    if not scored:
        return None
    score, best = max(scored, key=lambda x: x[0])
    return {"query": q, "top1": best, "score": score, "correct": best["ear"] == q["ear"]}


def collect_cards() -> tuple[list[dict], dict, dict]:
    samples = base.load_samples()
    complete = base.subset(samples, "complete")
    high = base.subset(samples, "high_quality")
    ce = base.track_disjoint_eval(complete, ADJACENT)
    he = base.track_disjoint_eval(high, ADJACENT)
    cmap = {ex["query"]["sid"]: ex for ex in ce["examples"]}
    hmap = {ex["query"]["sid"]: ex for ex in he["examples"]}

    meta = load_metadata()
    quality = load_quality()
    evidence = load_evidence()

    cards = []
    for ear in TARGETS:
        for r in read_csv(GALLERY / ear / "metadata.csv"):
            sid = r["sample_id"]
            frame = int(float(r["frame_idx"]))
            track = r["track_id"]
            ev_row = evidence.get((ear, track, str(frame)))
            ex = cmap.get(sid)
            protocol = "track_disjoint_complete"
            if ex is None:
                ex = fallback_prediction(sid, complete)
                protocol = "fallback_leave_one_track_out"
            if ex is None:
                pred, cos, correct = "", 0.0, False
            else:
                pred, cos, correct = ex["top1"]["ear"], ex["score"], ex["correct"]
            hx = hmap.get(sid)
            q = quality.get(sid, {})
            status, detail = evidence_status(r, ev_row)
            issue = q.get("issue_reason", "") or "无"
            images = build_sample_images(sid, r, ev_row)
            cards.append({
                "sid": sid, "ear": ear, "track": track, "frame": frame,
                "instance": r.get("instance_id", ""),
                "pred": pred, "cosine": cos, "correct": correct, "protocol": protocol,
                "pred_high": hx["top1"]["ear"] if hx else "",
                "cosine_high": hx["score"] if hx else "",
                "complete": q.get("complete_sample") == "true",
                "high": q.get("high_quality") == "true",
                "quality_status": q.get("quality_status", ""),
                "mask_components": q.get("mask_components", ""),
                "background": q.get("background_contamination_status", ""),
                "binding_status": r.get("binding_status", ""),
                "conflict_status": r.get("conflict_status", ""),
                "candidate_score": r.get("candidate_score", ""),
                "issue": issue,
                "ocr_text": (r.get("ocr_text") or "").strip(),
                "ocr_conf": r.get("ocr_conf", ""),
                "evidence_status": status,
                "evidence_detail": detail,
                "images": images,
            })
    return cards, ce, he


def write_template(cards: list[dict]) -> None:
    rows = []
    for c in cards:
        rows.append({
            "sample_id": c["sid"],
            "current_ear_id": c["ear"],
            "suspected_ear_id": c["pred"] if (c["pred"] and c["pred"] != c["ear"]) else "",
            "track_id": c["track"],
            "frame_idx": c["frame"],
            "predicted_ear_id": c["pred"],
            "cosine": round(c["cosine"], 6) if c["pred"] else "",
            "identity_decision": "",
            "evidence_status": c["evidence_status"],
            "evidence_detail": c["evidence_detail"],
            "quality_issue": c["issue"],
            "quality_status": c["quality_status"],
            "complete_sample": str(c["complete"]).lower(),
            "high_quality": str(c["high"]).lower(),
            "manual_note": "",
            "image_page": ("0827_vs_0795.html" if c["ear"] in PAIR else "weak_ids.html") + f"#{c['sid']}",
            "image_asset": f"assets/images/{c['sid']}_original.jpg",
        })
    base.write_csv(OUT / "adjudication_template.csv", rows,
                   ["sample_id", "current_ear_id", "suspected_ear_id", "track_id", "frame_idx",
                    "predicted_ear_id", "cosine", "identity_decision", "evidence_status",
                    "evidence_detail", "quality_issue", "quality_status", "complete_sample",
                    "high_quality", "manual_note", "image_page", "image_asset"])


CSS = """
:root{--bg:#f6f7fb;--card:#fff;--ink:#1f2430;--muted:#6b7280;--line:#e3e6ee;
--ok:#1a7f4b;--bad:#b3261e;--warn:#a15c00;--accent:#2557b8;}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.55 -apple-system,"Segoe UI","Noto Sans CJK SC",sans-serif}
header{background:#15203b;color:#fff;padding:22px 28px}
header h1{margin:0 0 6px;font-size:22px}
header p{margin:2px 0;color:#c9d3ea;font-size:13px}
main{max-width:1280px;margin:0 auto;padding:22px 20px 60px}
h2{font-size:18px;margin:28px 0 12px;border-left:4px solid var(--accent);padding-left:10px}
h3{font-size:15px;margin:20px 0 8px}
a{color:var(--accent)}
.summary{display:flex;flex-wrap:wrap;gap:12px;margin:14px 0}
.stat{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 16px;min-width:180px}
.stat b{display:block;font-size:22px}
.stat span{color:var(--muted);font-size:12px}
table{border-collapse:collapse;width:100%;background:var(--card);border:1px solid var(--line);border-radius:10px;overflow:hidden}
th,td{padding:8px 10px;border-bottom:1px solid var(--line);text-align:left;font-size:13px}
th{background:#eef1f8;font-weight:600}
tr:last-child td{border-bottom:none}
.note{background:#fff8e6;border:1px solid #f0d58c;border-radius:10px;padding:12px 16px;margin:16px 0}
.note ul{margin:6px 0 0 18px;padding:0}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:14px;margin:16px 0;box-shadow:0 1px 2px rgba(20,30,60,.04)}
.card.wrong{border-color:#e7b4b0;box-shadow:0 0 0 2px #fbe9e8}
.card-head{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin-bottom:10px}
.sid{font-weight:700;font-size:15px;font-family:ui-monospace,Menlo,monospace}
.tag{font-size:12px;padding:2px 8px;border-radius:999px;background:#eef1f8;color:#39445c}
.tag.bad{background:#fbe9e8;color:var(--bad)}
.tag.ok{background:#e7f5ec;color:var(--ok)}
.tag.warn{background:#fff1dc;color:var(--warn)}
.imgs{display:flex;flex-wrap:wrap;gap:10px;margin:8px 0 12px}
figure{margin:0;background:#fbfcfe;border:1px solid var(--line);border-radius:8px;padding:6px;width:200px}
figure.wide{width:380px}
figure img{display:block;width:100%;height:auto;border-radius:4px;background:#f2f2f2}
figcaption{font-size:11px;color:var(--muted);margin-top:5px;text-align:center}
.facts{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:6px 16px}
.facts div{font-size:12.5px}
.facts b{color:#39445c}
.linkbar{margin:10px 0 20px}
.linkbar a{display:inline-block;margin-right:10px;padding:7px 14px;background:var(--accent);color:#fff;border-radius:8px;text-decoration:none;font-size:13px}
.linkbar a.alt{background:#4b5b7c}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(210px,1fr));gap:12px}
.mini{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:8px;text-decoration:none;color:var(--ink)}
.mini img{width:100%;height:150px;object-fit:contain;background:#f4f5f9;border-radius:6px}
.mini .m{font-size:11px;color:var(--muted);word-break:break-all}
footer{margin-top:36px;color:var(--muted);font-size:12px}
"""


def esc(x) -> str:
    return (str(x).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            .replace('"', "&quot;"))


def img_tag(name, caption, cls=""):
    if not name:
        return (f'<figure class="{cls}"><div style="height:140px;display:flex;align-items:center;'
                f'justify-content:center;color:#b3261e;border:1px dashed #e7b4b0;border-radius:4px">'
                f'MISSING</div><figcaption>{esc(caption)}</figcaption></figure>')
    return (f'<figure class="{cls}"><img src="assets/images/{esc(name)}" alt="{esc(caption)}">'
            f'<figcaption>{esc(caption)}</figcaption></figure>')


def card_html(c: dict) -> str:
    wrong = bool(c["pred"]) and c["pred"] != c["ear"]
    ev_cls = "ok" if c["evidence_status"] == "ocr_match" else (
        "warn" if c["evidence_status"] in ("ocr_weak", "missing_bbox") else "bad")
    pred_cls = "bad" if wrong else "ok"
    imgs = [
        img_tag(c["images"].get("frame"), f"原始帧 f{c['frame']}", "wide"),
        img_tag(c["images"].get("original"), "牛体原图"),
        img_tag(c["images"].get("masked"), "Mask 裁剪"),
        img_tag(c["images"].get("mask_overlay"), "Mask 叠加"),
        img_tag(c["images"].get("ear"), "耳标区域放大"),
    ]
    if c["images"].get("binding"):
        imgs.append(img_tag(c["images"]["binding"], "绑定叠加图（Top1/alt Mask）", "wide"))
    facts = [
        ("当前 Ear ID", c["ear"]),
        ("Track ID", c["track"]),
        ("帧号", c["frame"]),
        ("实例 instance", c["instance"]),
        ("1-NN 预测身份", c["pred"] or "—"),
        ("预测余弦相似度", f"{c['cosine']:.4f}" if c["pred"] else "—"),
        ("高质量子集预测", (f"{c['pred_high']} / {c['cosine_high']:.4f}"
                       if c["pred_high"] else "—（无高质量）")),
        ("耳标证据状态", c["evidence_status"]),
        ("耳标证据明细", c["evidence_detail"]),
        ("metadata OCR", f"{c['ocr_text'] or '空'} / conf={c['ocr_conf'] or '—'}"),
        ("完整样本", "是" if c["complete"] else "否"),
        ("高质量样本", "是" if c["high"] else "否"),
        ("质量状态", c["quality_status"] or "—"),
        ("Mask 组件数", c["mask_components"] or "—"),
        ("背景污染", c["background"] or "—"),
        ("绑定状态", f"{c['binding_status']} / {c['conflict_status']}"),
        ("主要质量问题", c["issue"]),
        ("原始帧路径", c["images"].get("frame_path") or "未找到"),
    ]
    fact_html = "".join(f"<div><b>{esc(k)}：</b>{esc(v)}</div>" for k, v in facts)
    return (
        f'<div class="card{" wrong" if wrong else ""}" id="{esc(c["sid"])}">'
        f'<div class="card-head"><span class="sid">{esc(c["sid"])}</span>'
        f'<span class="tag">Ear {esc(c["ear"])}</span>'
        f'<span class="tag">Track {esc(c["track"])}</span>'
        f'<span class="tag">Frame {esc(c["frame"])}</span>'
        f'<span class="tag {pred_cls}">预测 {esc(c["pred"] or "—")}'
        f'{"  cos=%.4f" % c["cosine"] if c["pred"] else ""}</span>'
        f'<span class="tag {ev_cls}">{esc(c["evidence_status"])}</span>'
        f'<span class="tag {"warn" if c["high"] else ""}">{"高质量" if c["high"] else "完整/低质量"}</span>'
        f'</div><div class="imgs">{"".join(imgs)}</div>'
        f'<div class="facts">{fact_html}</div></div>'
    )


def page_shell(title: str, subtitle: str, body: str) -> str:
    return (
        "<!DOCTYPE html><html lang=\"zh-CN\"><head><meta charset=\"utf-8\">"
        f"<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">"
        f"<title>{esc(title)}</title><style>{CSS}</style></head><body>"
        f"<header><h1>{esc(title)}</h1><p>{esc(subtitle)}</p>"
        "<p>本页仅为人工核验材料：未修改任何标签、图库、Mask、特征或 metadata，未合并身份。</p></header>"
        f"<main>{body}</main>"
        "<footer>由 scripts/build_identity_adjudication.py 生成；图片为原图副本/叠加预览，原数据保持不变。</footer>"
        "</body></html>"
    )


def write_index(cards: list[dict], ce: dict) -> dict:
    by_ear = defaultdict(list)
    for c in cards:
        by_ear[c["ear"]].append(c)
    rows = []
    total_wrong = 0
    for ear in TARGETS:
        items = by_ear[ear]
        wrong = [c for c in items if c["pred"] and c["pred"] != ear]
        total_wrong += len(wrong)
        e = ce["per_ear"].get(ear, {})
        acc = (e["correct"] / e["eligible"]) if e.get("eligible") else None
        tracks = len({c["track"] for c in items})
        conf = Counter(c["pred"] for c in wrong)
        conf_txt = "; ".join(f"{k}×{v}" for k, v in conf.most_common()) or "—"
        acc_txt = f"{acc:.3f}" if acc is not None else "—"
        page = "0827_vs_0795.html" if ear in PAIR else "weak_ids.html"
        rows.append(
            f"<tr><td><a href=\"#{ear}\">{ear}</a></td><td>{len(items)}</td><td>{tracks}</td>"
            f"<td>{sum(1 for c in items if c['complete'])}</td>"
            f"<td>{sum(1 for c in items if c['high'])}</td>"
            f"<td>{len(wrong)}</td><td>{acc_txt}</td><td>{esc(conf_txt)}</td>"
            f"<td><a href=\"{page}\">核验页</a></td></tr>")

    ev_counter = Counter(c["evidence_status"] for c in cards)
    mutual = [c for c in cards if (c["ear"] == "0827" and c["pred"] == "0795")
              or (c["ear"] == "0795" and c["pred"] == "0827")]
    ev_bad = sum(1 for c in cards if c["evidence_status"] in
                 ("ocr_mismatch", "ocr_missing", "missing_bbox", "missing_frame_row", "frame_missing"))

    body = [
        "<div class=\"summary\">",
        f"<div class=\"stat\"><b>{len(cards)}</b><span>纳入核验样本</span></div>",
        f"<div class=\"stat\"><b>{total_wrong}</b><span>完整样本 1-NN 错误（Track-disjoint）</span></div>",
        f"<div class=\"stat\"><b>{len(mutual)}</b><span>0827 ↔ 0795 相互误判样本</span></div>",
        f"<div class=\"stat\"><b>{ev_bad}</b><span>耳标证据缺失/不一致/无法关联</span></div>",
        "</div>",
        "<div class=\"note\"><b>本轮定位</b><ul>"
        "<li>第一优先：0827 ↔ 0795 相互误判，需对照花纹、姿态、遮挡与耳标绑定证据判断混淆原因。</li>"
        "<li>第二优先：0696、0745、0716、0699，重点检查遮挡、邻牛混入、Mask 错误与 Track 身份切换。</li>"
        "<li>第三优先：0675，重点判断是否缺少高质量牛体区域，而非直接认定身份错误。</li>"
        "<li>所有判定仅写入 <code>adjudication_template.csv</code>，不自动改标签、不合并 0827/0795。</li>"
        "</ul></div>",
        "<div class=\"linkbar\"><a href=\"0827_vs_0795.html\">打开 0827 ↔ 0795 核验页</a>"
        "<a href=\"weak_ids.html\">打开弱 ID 核验页</a>"
        "<a class=\"alt\" href=\"adjudication_template.csv\">下载核验记录表</a></div>",
        "<h2>按 Ear ID 总览</h2>",
        "<table><thead><tr><th>Ear ID</th><th>样本</th><th>Track 数</th><th>完整</th>"
        "<th>高质量</th><th>1-NN 错误</th><th>Track-disjoint 准确率</th><th>主要误判去向</th><th>核验页</th>"
        "</tr></thead><tbody>", *rows, "</tbody></table>",
        "<h2>耳标证据状态分布</h2>",
        "<table><thead><tr><th>状态</th><th>样本数</th><th>含义</th></tr></thead><tbody>",
    ]
    meaning = {
        "ocr_match": "OCR 与 Ear ID 一致且置信度 ≥ 0.9",
        "ocr_weak": "OCR 与 Ear ID 一致但置信度 < 0.9",
        "ocr_mismatch": "OCR 文本为其他号码",
        "ocr_missing": "该样本无 OCR 文本",
        "missing_bbox": "耳标检测框缺失",
        "missing_frame_row": "selected_frames 无该帧记录",
        "frame_missing": "原始帧文件不存在",
    }
    for st in STATUS_ORDER:
        if ev_counter.get(st):
            body.append(f"<tr><td>{st}</td><td>{ev_counter[st]}</td><td>{meaning.get(st, '')}</td></tr>")
    body.append("</tbody></table>")

    body.append("<h2>各 Ear ID 样本清单</h2>")
    for ear in TARGETS:
        items = by_ear[ear]
        body.append(f"<h3 id=\"{ear}\">{ear}（{len(items)} 条）</h3><div class=\"grid\">")
        for c in items:
            flag = "bad" if (c["pred"] and c["pred"] != ear) else "ok"
            src = (f"assets/images/{c['sid']}_original.jpg" if c["images"].get("original")
                   else f"assets/images/{c['sid']}_frame.jpg")
            page = "0827_vs_0795.html" if ear in PAIR else "weak_ids.html"
            body.append(
                f"<a class=\"mini\" href=\"{page}#{c['sid']}\">"
                f"<img src=\"{src}\" alt=\"{c['sid']}\">"
                f"<div><b>{esc(c['sid'])}</b></div>"
                f"<div class=\"m\">track={esc(c['track'])} · f{c['frame']} · pred="
                f"<span class=\"tag {flag}\">{esc(c['pred'] or '—')}</span></div>"
                f"<div class=\"m\">{esc(c['evidence_status'])}</div></a>")
        body.append("</div>")

    html = page_shell("9_25_expanded 弱 ID 身份核验总览",
                      f"生成时间 {datetime.now().astimezone().isoformat(timespec='seconds')} · "
                      f"范围：0827/0795/0696/0745/0716/0699/0675", "".join(body))
    (OUT / "index.html").write_text(html, encoding="utf-8")
    return {"mutual": mutual, "ev_counter": ev_counter, "ev_bad": ev_bad,
            "total_wrong": total_wrong, "by_ear": by_ear}


def write_pair_page(cards: list[dict]) -> dict:
    c0827 = [c for c in cards if c["ear"] == "0827"]
    c0795 = [c for c in cards if c["ear"] == "0795"]
    a = [c for c in c0827 if c["pred"] == "0795"]
    b = [c for c in c0795 if c["pred"] == "0827"]
    body = [
        "<div class=\"linkbar\"><a href=\"index.html\">返回总览</a>"
        "<a class=\"alt\" href=\"adjudication_template.csv\">核验记录表</a></div>",
        "<div class=\"note\"><b>核验要点</b><ul>"
        "<li>先看原始帧中两头牛是否同时出现、耳标框是否落在正确牛体上（邻牛混入/绑定错误）。</li>"
        "<li>再比较牛体原图与 Mask 叠加，判断是花纹相似、姿态相似还是遮挡导致相似度偏高。</li>"
        "<li>最后对照耳标区域放大图与 OCR 证据；OCR 属于其他号码时优先怀疑身份绑定，而非花纹。</li>"
        "<li>即使证据支持改归属，也只填 <code>relabel_candidate</code>，不直接修改标签或合并 0827/0795。</li>"
        "</ul></div>",
        "<h2>相互误判统计</h2>",
        "<table><thead><tr><th>方向</th><th>样本数</th><th>说明</th></tr></thead><tbody>",
        f"<tr><td>0827 → 0795</td><td>{len(a)}</td><td>当前 Ear ID 为 0827，Track-disjoint 1-NN 判为 0795</td></tr>",
        f"<tr><td>0795 → 0827</td><td>{len(b)}</td><td>当前 Ear ID 为 0795，Track-disjoint 1-NN 判为 0827</td></tr>",
        f"<tr><td><b>合计</b></td><td><b>{len(a) + len(b)}</b></td><td>仅统计完整样本协议下的相互误判</td></tr>",
        "</tbody></table>",
        f"<h2>A. 真实 0827 → 预测 0795（{len(a)} 条）</h2>",
    ]
    body += [card_html(c) for c in a] or ["<p>无。</p>"]
    body.append(f"<h2>B. 真实 0795 → 预测 0827（{len(b)} 条）</h2>")
    body += [card_html(c) for c in b] or ["<p>无。</p>"]
    other = [c for c in c0827 + c0795 if c not in a and c not in b]
    body.append(f"<h2>C. 其余 0827 / 0795 样本对照（{len(other)} 条）</h2>")
    body.append("<p>这些样本预测正确或误判到其他身份，用于对照花纹与耳标证据。</p>")
    body += [card_html(c) for c in other]
    html = page_shell("0827 ↔ 0795 相互混淆核验",
                      f"生成时间 {datetime.now().astimezone().isoformat(timespec='seconds')} · "
                      f"0827 共 {len(c0827)} 条，0795 共 {len(c0795)} 条", "".join(body))
    (OUT / "0827_vs_0795.html").write_text(html, encoding="utf-8")
    return {"a": len(a), "b": len(b), "other": len(other)}


def write_weak_page(cards: list[dict], ce: dict) -> dict:
    by_ear = defaultdict(list)
    for c in cards:
        if c["ear"] in WEAK:
            by_ear[c["ear"]].append(c)
    body = [
        "<div class=\"linkbar\"><a href=\"index.html\">返回总览</a>"
        "<a href=\"0827_vs_0795.html\">0827 ↔ 0795 页</a>"
        "<a class=\"alt\" href=\"adjudication_template.csv\">核验记录表</a></div>",
        "<div class=\"note\"><b>核验原则</b><ul>"
        "<li>重点检查遮挡、邻牛混入、Mask 错误，以及 Track 是否存在身份切换（跨帧观察同一 Track 的耳标）。</li>"
        "<li>不要仅凭外观相似修改身份；外观相似只能作为 <code>relabel_candidate</code> 的必要条件之一。</li>"
        "<li>0675 优先判断是否缺少高质量牛体区域（Mask 组件多、背景污染高、无高质量样本）。</li>"
        "<li>证据不足填 <code>uncertain</code>；样本不可用于身份训练填 <code>reject</code>。</li>"
        "</ul></div>",
    ]
    for ear in WEAK:
        items = by_ear[ear]
        e = ce["per_ear"].get(ear, {})
        wrong = [c for c in items if c["pred"] and c["pred"] != ear]
        acc = (e["correct"] / e["eligible"]) if e.get("eligible") else None
        conf = Counter(c["pred"] for c in wrong)
        body.append(
            f"<h2 id=\"{ear}\">{ear}（{len(items)} 条，Track {len({c['track'] for c in items})} 个，"
            f"错误 {len(wrong)} 条，准确率 {f'{acc:.3f}' if acc is not None else '—'}）</h2>")
        body.append("<p>主要误判去向：" +
                    (esc("; ".join(f"{k}×{v}" for k, v in conf.most_common())) or "—") + "</p>")
        body += [card_html(c) for c in items]
    html = page_shell("弱 ID 人工身份核验（0696 / 0745 / 0716 / 0699 / 0675）",
                      f"生成时间 {datetime.now().astimezone().isoformat(timespec='seconds')}",
                      "".join(body))
    (OUT / "weak_ids.html").write_text(html, encoding="utf-8")
    return {ear: len(by_ear[ear]) for ear in WEAK}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    IMG.mkdir(parents=True, exist_ok=True)
    cards, ce, he = collect_cards()
    write_template(cards)
    info = write_index(cards, ce)
    pair = write_pair_page(cards)
    weak = write_weak_page(cards, ce)

    high_mutual = sum(1 for c in cards if c["high"] and (
        (c["ear"] == "0827" and c["pred_high"] == "0795") or
        (c["ear"] == "0795" and c["pred_high"] == "0827")))
    print(f"output: {OUT}")
    print(f"samples: {len(cards)}")
    print("per-id:", {ear: len(info['by_ear'][ear]) for ear in TARGETS})
    print("wrong:", info["total_wrong"])
    print("0827<->0795 mutual (complete):", len(info["mutual"]),
          f"(0827->0795={pair['a']}, 0795->0827={pair['b']})")
    print("0827<->0795 mutual (high-quality):", high_mutual)
    print("evidence bad:", info["ev_bad"], dict(info["ev_counter"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
