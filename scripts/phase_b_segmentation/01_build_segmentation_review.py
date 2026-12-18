#!/usr/bin/env python3
"""阶段3：已保留耳标身份的牛体分割与裁剪，并生成人工审核页。

流程：
  1. 读取 9_25 / 9_26 人工审核决策，仅保留 confirmed / corrected 的候选；
  2. 从 candidate_pool/<date>/track_*/ocr_results.json 取该编号对应的清晰帧；
  3. 从原始视频解出全帧；
  4. COCO yolov8s-seg 做牛体实例分割（class 19 cow）；
  5. 用耳标框中心与牛体 Mask/框关联目标奶牛；
  6. 输出全帧标注、Mask、牛体裁剪、白底 Mask 裁剪；
  7. 生成 outputs/stage3_seg_review/index.html 人工审核页。

只读耳标项目数据与原始视频，不修改任何已有产物。
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

WORKSPACE = Path("/data1/cow_multiview_new")
EAR = WORKSPACE / "cow_ear_tag_detection"
PROJECT = WORKSPACE / "cow_cross_time_reid"
DEC_DIR = EAR / "ear_id_candidates/identity_review/decisions"
POOL_ROOT = EAR / "candidate_pool"
VIDEO_ROOT = EAR / "raw_videos"
SEG_MODEL = PROJECT / "external/yolov8s-seg.pt"
OUT = PROJECT / "outputs/stage3_seg_review"

DEC_FILES = {"9_25": DEC_DIR / "ear_tag_review_925_decisions.csv",
             "9_26": DEC_DIR / "ear_tag_review_926_decisions.csv",
             "9_27": DEC_DIR / "ear_tag_review_927_decisions.csv",
             "9_28": DEC_DIR / "ear_tag_review_928_decisions.csv"}
KEEP = {"confirmed", "corrected"}
FRAMES_PER_ID = 4
CROP_PAD = 0.15

ROWS: list[dict] = []


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def load_proposals(date: str) -> dict[str, str]:
    """proposed_ear_id -> final_ear_id，仅保留 confirmed/corrected。"""
    mapping: dict[str, str] = {}
    for r in read_csv(DEC_FILES[date]):
        if r["decision"].strip() in KEEP:
            final = r["final_ear_id"].strip() or r["proposed_ear_id"].strip()
            mapping[r["proposed_ear_id"].strip()] = final
    return mapping


def pick_frames(date: str, proposals: dict[str, str]) -> list[dict]:
    """按编号选择轨迹中最清晰的帧，每个最终身份最多 FRAMES_PER_ID 帧。"""
    pool = POOL_ROOT / date
    by_winner: dict[str, list[dict]] = defaultdict(list)
    for track_dir in sorted(p for p in pool.iterdir() if p.is_dir() and p.name.startswith("track_")):
        ocr_path = track_dir / "ocr_results.json"
        if not ocr_path.is_file():
            continue
        ocr = json.loads(ocr_path.read_text(encoding="utf-8"))
        winner = str(ocr.get("vote_winner") or "").strip()
        if winner not in proposals:
            continue
        # 9_25/9_26 用 all_frames + 逐帧 ocr_best；9_27 用 frames + bbox=[cx,cy,bw,bh]
        raw_frames = ocr.get("all_frames") or ocr.get("frames") or []
        track_ocr_conf = float(ocr.get("best_frame_ocr_conf") or 0.0)
        legacy = "all_frames" in ocr
        best: list[dict] = []
        for fr in raw_frames:
            if legacy:
                ob = fr.get("ocr_best") or {}
                if ob.get("digits") != winner or not ob.get("qualified"):
                    continue
                conf = float(ob.get("conf") or 0)
                bbox = [int(v) for v in fr["bbox"]]
            else:
                conf = track_ocr_conf
                b = [float(v) for v in fr["bbox"]]
                bbox = [int(b[0] - b[2] / 2), int(b[1] - b[3] / 2),
                        int(b[0] + b[2] / 2), int(b[1] + b[3] / 2)]
            area = float(fr.get("area_px") or 1)
            best.append({
                "date": date,
                "ear_id": proposals[winner],
                "proposal_id": winner,
                "track_id": int(ocr.get("track_id") or 0),
                "track_dir": track_dir.name,
                "frame_idx": int(fr["frame_idx"]),
                "bbox": bbox,
                "ocr_conf": conf,
                "area_px": area,
                "score": conf * math.sqrt(area),
            })
        best.sort(key=lambda x: x["score"], reverse=True)
        by_winner[winner].extend(best[:2])

    selected: list[dict] = []
    groups: dict[str, list[dict]] = defaultdict(list)
    for winner, frames in by_winner.items():
        frames.sort(key=lambda x: x["score"], reverse=True)
        groups[proposals[winner]].append(frames)

    for ear_id, lists in groups.items():
        picked: list[dict] = []
        seen: set[int] = set()
        depth = 0
        while len(picked) < FRAMES_PER_ID and any(depth < len(lst) for lst in lists):
            for lst in sorted(lists, key=len):
                if depth < len(lst):
                    f = lst[depth]
                    if f["frame_idx"] not in seen:
                        seen.add(f["frame_idx"])
                        picked.append(f)
                if len(picked) >= FRAMES_PER_ID:
                    break
            depth += 1
        selected.extend(picked)
    return selected


def assoc(ear_bbox: list[int], masks: np.ndarray, boxes: np.ndarray) -> tuple[int, str]:
    if len(boxes) == 0:
        return -1, "none"
    h, w = masks.shape[1], masks.shape[2]
    cx = int(np.clip((ear_bbox[0] + ear_bbox[2]) / 2, 0, w - 1))
    cy = int(np.clip((ear_bbox[1] + ear_bbox[3]) / 2, 0, h - 1))

    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    inside = [i for i in range(len(boxes)) if masks[i, cy, cx] > 0.5]
    if inside:
        return min(inside, key=lambda i: areas[i]), "mask_contains"
    in_box = [i for i in range(len(boxes))
              if boxes[i, 0] <= cx <= boxes[i, 2] and boxes[i, 1] <= cy <= boxes[i, 3]]
    if in_box:
        return min(in_box, key=lambda i: areas[i]), "bbox_contains"
    centers = np.stack([(boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2], axis=1)
    dist = np.hypot(centers[:, 0] - cx, centers[:, 1] - cy)
    i = int(np.argmin(dist))
    return i, "nearest"


def draw_all(frame: np.ndarray, masks: np.ndarray, boxes: np.ndarray, confs: np.ndarray,
             target: int, ear_bbox: list[int], digits: str) -> np.ndarray:
    out = frame.copy()
    colors = [(255, 160, 60), (60, 200, 255), (180, 120, 255), (80, 220, 120), (255, 80, 180)]
    for i in range(len(boxes)):
        m = masks[i] > 0.5
        color = colors[i % len(colors)]
        overlay = np.zeros_like(out)
        overlay[m] = color
        out = cv2.addWeighted(out, 1.0, overlay, 0.35, 0)
        x1, y1, x2, y2 = [int(v) for v in boxes[i]]
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        cv2.putText(out, f"#{i} cow {confs[i]:.2f}", (x1, max(18, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    if target >= 0:
        x1, y1, x2, y2 = [int(v) for v in boxes[target]]
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 0), 4)
        cv2.putText(out, f"TARGET #{target} {confs[target]:.2f}", (x1, max(24, y1 - 30)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    ex1, ey1, ex2, ey2 = ear_bbox
    cv2.rectangle(out, (ex1, ey1), (ex2, ey2), (0, 255, 255), 3)
    cv2.putText(out, f"TAG {digits}", (ex1, max(20, ey1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    return out


def save_jpg(path: Path, img: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), img, [int(cv2.IMWRITE_JPEG_QUALITY), 90])


def main() -> None:
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--dates", default="9_25,9_26")
    ap.add_argument("--limit", type=int, default=0, help="每个日期最多处理帧数，0 为不限")
    ap.add_argument("--device", type=int, default=1)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--conf", type=float, default=0.15)
    ap.add_argument("--out", default=None, help="输出目录；默认 outputs/stage3_seg_review")
    ap.add_argument("--page-only", action="store_true", help="不重跑推理，仅用 instances.csv 重建页面")
    args = ap.parse_args()

    if args.out:
        OUT = Path(args.out)

    if args.page_only:
        rows = read_csv(OUT / "instances.csv")
        for r in rows:
            try:
                r["images"] = json.loads(r.get("images") or "[]")
            except json.JSONDecodeError:
                r["images"] = []
        (OUT / "index.html").write_text(build_page(rows), encoding="utf-8")
        print(f"已重建页面：{OUT / 'index.html'}")
        return

    model = YOLO(str(SEG_MODEL))
    OUT.mkdir(parents=True, exist_ok=True)

    for date in [d.strip() for d in args.dates.split(",") if d.strip()]:
        proposals = load_proposals(date)
        frames = pick_frames(date, proposals)
        if args.limit:
            frames = frames[:args.limit]
        print(f"[{date}] 保留编号 {len(proposals)}，选中帧 {len(frames)}")

        cap = cv2.VideoCapture(str(VIDEO_ROOT / f"{date}.mp4"))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        for n, item in enumerate(frames, 1):
            cap.set(cv2.CAP_PROP_POS_FRAMES, item["frame_idx"])
            ok, frame = cap.read()
            if not ok or frame is None:
                ROWS.append({**{k: item[k] for k in ("date", "ear_id", "proposal_id", "track_id", "frame_idx", "track_dir")},
                             "status": "frame_read_failed", "images": []})
                continue

            res = model.predict(frame, imgsz=args.imgsz, conf=args.conf, iou=0.5,
                                classes=[19], device=args.device, retina_masks=True,
                                max_det=60, verbose=False)[0]
            if res.masks is not None and len(res.masks.data):
                masks = res.masks.data.cpu().numpy()
                boxes = res.boxes.xyxy.cpu().numpy()
                confs = res.boxes.conf.cpu().numpy()
                if masks.shape[1:] != frame.shape[:2]:
                    masks = np.stack([cv2.resize(m, (frame.shape[1], frame.shape[0]),
                                                 interpolation=cv2.INTER_NEAREST) for m in masks])
            else:
                masks = np.zeros((0, frame.shape[0], frame.shape[1]), dtype=np.float32)
                boxes = np.zeros((0, 4), dtype=np.float32)
                confs = np.zeros((0,), dtype=np.float32)

            target, method = assoc(item["bbox"], masks, boxes)
            sub = OUT / date / item["ear_id"] / f"{item['track_dir']}_f{item['frame_idx']}"
            full = draw_all(frame, masks, boxes, confs, target, item["bbox"], item["ear_id"])
            save_jpg(sub / "full_overlay.jpg", full)
            imgs = ["full_overlay.jpg"]

            iou_mask = 0.0
            if target >= 0:
                m = (masks[target] > 0.5).astype(np.uint8)
                iou_mask = float(m.mean())
                x1, y1, x2, y2 = [int(v) for v in boxes[target]]
                pad_w, pad_h = int((x2 - x1) * CROP_PAD), int((y2 - y1) * CROP_PAD)
                cx1, cy1 = max(0, x1 - pad_w), max(0, y1 - pad_h)
                cx2, cy2 = min(frame.shape[1], x2 + pad_w), min(frame.shape[0], y2 + pad_h)
                crop = frame[cy1:cy2, cx1:cx2].copy()
                mcrop = m[cy1:cy2, cx1:cx2]
                white = crop.copy()
                white[mcrop == 0] = (255, 255, 255)
                mask_vis = np.zeros_like(crop)
                mask_vis[mcrop > 0] = (255, 255, 255)
                save_jpg(sub / "cow_crop.jpg", crop)
                save_jpg(sub / "cow_masked_white.jpg", white)
                save_jpg(sub / "target_mask.jpg", mask_vis)
                imgs += ["cow_crop.jpg", "cow_masked_white.jpg", "target_mask.jpg"]

            ROWS.append({
                "date": date,
                "ear_id": item["ear_id"],
                "proposal_id": item["proposal_id"],
                "track_id": item["track_id"],
                "track_dir": item["track_dir"],
                "frame_idx": item["frame_idx"],
                "ear_bbox": item["bbox"],
                "ocr_conf": round(item["ocr_conf"], 4),
                "status": "ok" if target >= 0 else "no_cow",
                "assoc_method": method,
                "instance_id": target,
                "instance_conf": round(float(confs[target]), 4) if target >= 0 else "",
                "mask_ratio": round(iou_mask, 4) if target >= 0 else "",
                "images": imgs,
            })
            if n % 20 == 0:
                print(f"  {n}/{len(frames)}")
        cap.release()

    (OUT / "instances.csv").write_text("", encoding="utf-8")
    with (OUT / "instances.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "date", "ear_id", "proposal_id", "track_id", "track_dir", "frame_idx", "ear_bbox", "ocr_conf",
            "status", "assoc_method", "instance_id", "instance_conf", "mask_ratio", "images"])
        writer.writeheader()
        for r in ROWS:
            writer.writerow({**r, "ear_bbox": json.dumps(r.get("ear_bbox", [])),
                             "images": json.dumps(r.get("images", []), ensure_ascii=False)})

    (OUT / "index.html").write_text(build_page(ROWS), encoding="utf-8")
    ok = sum(1 for r in ROWS if r.get("status") == "ok")
    print(f"完成：{len(ROWS)} 帧，关联成功 {ok}，页面 {OUT / 'index.html'}")


def build_page(rows: list[dict]) -> str:
    data = {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "frames": rows,
    }
    payload = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    dates = sorted({str(r.get("date", "")).strip() for r in rows if r.get("date")})
    tag = "".join(d.replace("_", "") for d in dates) or "all"
    return (PAGE.replace("__PAYLOAD__", payload)
                .replace("__DATE_TAG__", tag)
                .replace("__DATE_LIST__", "、".join(dates) or "全部日期"))


PAGE = """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>奶牛分割与裁剪审核</title>
<style>
:root{--bg:#f4f6f9;--card:#fff;--line:#dde3ea;--ink:#1b2330;--muted:#65707f;--ok:#0b7a3e;--bad:#b91c1c;--warn:#b45309;--accent:#1d4ed8}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font-family:system-ui,-apple-system,"Segoe UI","Noto Sans CJK SC",sans-serif}
header{position:sticky;top:0;z-index:20;background:#111827;color:#fff;padding:12px 18px}
h1{margin:0 0 6px;font-size:18px}.stats{display:flex;gap:18px;flex-wrap:wrap;font-size:13px;color:#cbd5e1}
.stats b{color:#fff;font-size:16px;margin-right:3px}
.toolbar{display:flex;gap:8px;flex-wrap:wrap;align-items:center;padding:10px 18px;background:#fff;border-bottom:1px solid #dde3ea;position:sticky;top:76px;z-index:19}
.toolbar input,.toolbar select,.toolbar button,.btnlike{padding:6px 10px;border:1px solid #dde3ea;border-radius:8px;background:#fff;cursor:pointer;font-size:13px}
.toolbar button.primary{background:var(--accent);color:#fff;border-color:var(--accent)}
.progress{flex:1;min-width:150px;max-width:300px}.progress .bar{height:8px;background:#e5e7eb;border-radius:999px;overflow:hidden}
.progress .bar i{display:block;height:100%;background:var(--ok);width:0}.progress span{font-size:12px;color:var(--muted)}
.filters{display:flex;gap:6px;flex-wrap:wrap;padding:8px 18px;background:#fff;border-bottom:1px solid #dde3ea}
.filters button{padding:5px 12px;border:1px solid #dde3ea;border-radius:999px;background:#fff;cursor:pointer;font-size:12px}
.filters button.on{background:#111827;color:#fff;border-color:#111827}
main{padding:16px 18px 60px}.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(470px,1fr));gap:14px}
.card{background:#fff;border:1px solid #dde3ea;border-radius:12px;padding:12px;display:flex;flex-direction:column;gap:8px}
.card.done{border-color:#86efac}.card[data-decision='seg_bad']{border-color:#fca5a5}.card[data-decision='interference']{border-color:#fcd34d}
.hd{display:flex;justify-content:space-between;align-items:center;gap:8px}.hd .id{font-size:21px;font-weight:700;letter-spacing:1px}
.badge{font-size:11px;color:#fff;border-radius:999px;padding:2px 9px;background:#334155}.badge.ok{background:#0b7a3e}.badge.bad{background:#b91c1c}
.meta{font-size:12px;color:#65707f;line-height:1.6}
.imgs{display:grid;grid-template-columns:1.4fr 1fr 1fr 1fr;gap:5px}
.imgs img{width:100%;height:110px;object-fit:cover;border-radius:7px;background:#e5e7eb;cursor:zoom-in;border:1px solid #e2e8f0}
.imgs .wide{height:110px}
.actions{display:flex;gap:6px;flex-wrap:wrap}.actions button{padding:5px 10px;border-radius:8px;border:1px solid #dde3ea;background:#fff;cursor:pointer;font-size:12px}
.actions button.on{background:#111827;color:#fff;border-color:#111827}
.note{width:100%;padding:6px 8px;border:1px solid #dde3ea;border-radius:8px;font-size:12px}
.decision{font-size:12px;color:#65707f;min-height:16px}
table{border-collapse:collapse;width:100%;background:#fff;font-size:12px}th,td{border:1px solid #e5e9ef;padding:5px;text-align:left}
th{background:#1f2937;color:#fff}.hidden{display:none}
.lightbox{position:fixed;inset:0;background:rgba(15,23,42,.9);display:none;align-items:center;justify-content:center;flex-direction:column;gap:8px;z-index:99}
.lightbox.on{display:flex}.lightbox img{max-width:94vw;max-height:86vh;background:#fff;border-radius:8px}
.lightbox .cap{color:#e2e8f0;font-size:13px}.lightbox .close{position:absolute;top:14px;right:20px;color:#fff;font-size:28px;cursor:pointer}
.toast{position:fixed;bottom:20px;left:50%;transform:translateX(-50%);background:#111827;color:#fff;padding:8px 16px;border-radius:999px;font-size:13px;opacity:0;transition:.2s}
.toast.on{opacity:1}
</style></head><body>
<header><h1>奶牛分割与裁剪审核 <span style="font-size:12px;color:#9ca3af">__DATE_LIST__ · 仅保留已确认/已修正耳标身份</span></h1><div class="stats" id="stats"></div></header>
<div class="toolbar">
  <input type="text" id="search" placeholder="搜索 Ear ID / 轨迹 / 帧号">
  <select id="date"><option value="">全部日期</option><option>9_25</option><option>9_26</option><option>9_27</option></select>
  <div class="progress"><div class="bar"><i id="bar"></i></div><span id="prog"></span></div>
  <button class="primary" onclick="exportCSV()">导出 CSV</button>
  <button onclick="exportJSON()">导出 JSON</button>
  <label class="btnlike">导入 JSON<input type="file" accept=".json" onchange="importJSON(this)" style="display:none"></label>
  <button onclick="resetAll()">清空</button>
</div>
<div class="filters" id="filters">
  <button data-f="all" class="on">全部</button>
  <button data-f="todo">待审核</button>
  <button data-f="ok">裁剪正确</button>
  <button data-f="interference">有干扰</button>
  <button data-f="seg_bad">分割不完整</button>
  <button data-f="discard">丢弃</button>
</div>
<main><div class="grid" id="grid"></div></main>
<div class="lightbox" id="lightbox" onclick="if(event.target.id==='lightbox')closeBox()"><span class="close" onclick="closeBox()">×</span><img id="lbImg"><div class="cap" id="lbCap"></div></div>
<div class="toast" id="toast"></div>
<script>
const DATA=__PAYLOAD__;
const KEY='cow_seg_review_stage3___DATE_TAG___v1';
let store={};try{store=JSON.parse(localStorage.getItem(KEY)||'{}')}catch(e){store={}}
const $=s=>document.querySelector(s);
const esc=s=>String(s==null?'':s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const LABEL={ok:'裁剪正确',interference:'有干扰',seg_bad:'分割不完整',discard:'丢弃'};
function k(r){return r.date+':'+r.ear_id+':'+r.track_id+':'+r.frame_idx}
function save(){try{localStorage.setItem(KEY,JSON.stringify(store))}catch(e){}}
function toast(m){const t=$('#toast');t.textContent=m;t.classList.add('on');setTimeout(()=>t.classList.remove('on'),1400)}
function counts(){const c={ok:0,interference:0,seg_bad:0,discard:0};DATA.frames.forEach(r=>{const d=store[k(r)];if(d&&c[d.decision]!==undefined)c[d.decision]++});c.todo=DATA.frames.length-c.ok-c.interference-c.seg_bad-c.discard;return c}
function renderStats(){const c=counts(),n=DATA.frames.length,ids=new Set(DATA.frames.map(r=>r.date+':'+r.ear_id)).size,ok=DATA.frames.filter(r=>r.status==='ok').length;
 $('#stats').innerHTML=`<span><b>${n}</b>帧</span><span><b>${ids}</b>个身份</span><span><b>${ok}</b>帧关联成功</span><span><b>${c.todo}</b>待审核</span>`;
 const done=n-c.todo;$('#bar').style.width=(n?done/n*100:0)+'%';$('#prog').textContent=`已审核 ${done}/${n}`}
function imgRow(r){const base=`./${r.date}/${r.ear_id}/${r.track_dir||('track_'+String(r.track_id).padStart(5,'0'))}_f${r.frame_idx}/`;
 const files=r.images&&r.images.length?r.images:[];
 if(!files.length)return '<div class="meta">无裁剪图（未关联到奶牛）</div>';
 return '<div class="imgs">'+files.map(f=>`<img loading="lazy" src="${esc(base+f)}" onclick="openBox('${esc(base+f)}','${esc(r.ear_id)} f${r.frame_idx} ${esc(f)}')">`).join('')+'</div>'}
function card(r){const d=store[k(r)]||{},act=d.decision||'';
 return `<div class="card ${act?'done':''}" data-key="${esc(k(r))}" data-date="${esc(r.date)}" data-id="${esc(r.ear_id)}" data-decision="${esc(act)}">
  <div class="hd"><span class="id">${esc(r.ear_id)}</span><span class="badge ${r.status==='ok'?'ok':'bad'}">${esc(r.status)}</span></div>
  <div class="meta">${esc(r.date)} · 轨迹 ${r.track_id} · 帧 ${r.frame_idx} · 关联 ${esc(r.assoc_method)} · 实例置信度 ${esc(r.instance_conf)} · Mask占比 ${esc(r.mask_ratio)} · 耳标OCR ${esc(r.ocr_conf)}</div>
  ${imgRow(r)}
  <div class="actions">${['ok','interference','seg_bad','discard'].map(v=>`<button class="${act===v?'on':''}" onclick="decide(this,'${v}')">${LABEL[v]}</button>`).join('')}</div>
  <input class="note" placeholder="备注（可选）" value="${d.note?esc(d.note):''}" onchange="setNote('${esc(k(r))}',this.value)">
  <div class="decision">${d.decision?LABEL[d.decision]+(d.reviewed_at?' · '+d.reviewed_at.replace('T',' ').slice(0,16):''):''}</div>
 </div>`}
function decide(btn,v){const card=btn.closest('.card'),key=card.dataset.key,d=store[key]||{};
 d.decision=d.decision===v?'':v;d.reviewed_at=new Date().toISOString();store[key]=d;save();
 card.dataset.decision=d.decision;card.classList.toggle('done',!!d.decision);
 card.querySelectorAll('.actions button').forEach(b=>b.classList.toggle('on',b.textContent.trim()===LABEL[d.decision]));
 card.querySelector('.decision').textContent=d.decision?LABEL[d.decision]+' · '+d.reviewed_at.replace('T',' ').slice(0,16):'';
 renderStats();applyFilter()}
function setNote(key,v){const d=store[key]||{};d.note=v;d.reviewed_at=d.reviewed_at||new Date().toISOString();store[key]=d;save()}
let filterMode='all';
function applyFilter(){const q=$('#search').value.trim().toLowerCase(),date=$('#date').value;
 document.querySelectorAll('#grid .card').forEach(card=>{const d=store[card.dataset.key];let show=true;
  if(filterMode==='todo')show=!d||!d.decision;else if(filterMode!=='all')show=!!d&&d.decision===filterMode;
  if(date&&card.dataset.date!==date)show=false;
  if(q)show=show&&(card.dataset.id.toLowerCase().includes(q)||card.dataset.key.toLowerCase().includes(q));
  card.classList.toggle('hidden',!show)})}
function openBox(src,cap){$('#lbImg').src=src;$('#lbCap').textContent=cap;$('#lightbox').classList.add('on')}
function closeBox(){$('#lightbox').classList.remove('on')}
function dl(name,text,type){const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([text],{type:type||'text/plain;charset=utf-8'}));a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000)}
function cell(v){return '"'+String(v==null?'':v).replace(/"/g,'""')+'"'}
function exportCSV(){const head=['date','ear_id','track_id','frame_idx','status','assoc_method','instance_conf','mask_ratio','decision','note','reviewed_at'];
 const lines=[head.map(cell).join(',')].concat(DATA.frames.map(r=>{const d=store[k(r)]||{};return [r.date,r.ear_id,r.track_id,r.frame_idx,r.status,r.assoc_method,r.instance_conf,r.mask_ratio,d.decision||'',d.note||'',d.reviewed_at||''].map(cell).join(',')}));
 dl('cow_seg_review___DATE_TAG___decisions.csv','\\ufeff'+lines.join('\\r\\n'),'text/csv;charset=utf-8');toast('已导出 CSV')}
function exportJSON(){dl('cow_seg_review___DATE_TAG___decisions.json',JSON.stringify({version:1,exported_at:new Date().toISOString(),decisions:store},null,2),'application/json');toast('已导出 JSON')}
function importJSON(inp){const f=inp.files[0];if(!f)return;const rd=new FileReader();rd.onload=()=>{try{const o=JSON.parse(rd.result),d=o.decisions||o;let n=0;for(const key in d){store[key]=d[key];n++}save();location.reload()}catch(e){alert('导入失败：'+e.message)}};rd.readAsText(f,'utf-8');inp.value=''}
function resetAll(){if(confirm('确定清空本机审核结果？不影响原始文件。')){store={};save();location.reload()}}
document.querySelectorAll('#filters button').forEach(b=>b.onclick=()=>{filterMode=b.dataset.f;document.querySelectorAll('#filters button').forEach(x=>x.classList.toggle('on',x===b));applyFilter()});
$('#search').oninput=applyFilter;$('#date').onchange=applyFilter;
document.addEventListener('keydown',e=>{if(e.key==='Escape')closeBox()});
$('#grid').innerHTML=DATA.frames.map(card).join('');
renderStats();applyFilter();
</script></body></html>"""


if __name__ == "__main__":
    main()
