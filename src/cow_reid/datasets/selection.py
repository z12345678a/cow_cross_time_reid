"""标注样本分层抽样与标注材料生成（只读源图，不写标注真值）。

数据源：data/manifests/images_manifest.csv + data/images/
检测器：configs/models/cow_det.yaml 登记的权重（相对路径 + SHA256）
"""
from __future__ import annotations

import csv
import html
import os
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from cow_reid.data.manifest import read_csv, sha256_file

PER_VIDEO_DEFAULT = 50
QUOTAS_DEFAULT = {"normal": 20, "crowded": 12, "adhesion": 10, "edge": 8}
CATEGORY_CN = {
    "normal": "普通场景",
    "crowded": "奶牛拥挤",
    "adhesion": "遮挡/相邻粘连",
    "edge": "画面边缘截断",
}
MIN_GAP_S = 20.0


# --------------------------------------------------------------------------
# 帧索引与检测预筛
# --------------------------------------------------------------------------
def load_frame_index(manifest_path: Path, project_root: Path) -> list[dict]:
    rows = []
    for r in read_csv(manifest_path):
        rel_path = r["rel_path"]
        rows.append(
            {
                "video": r["video"],
                "frame_index": int(r["frame_index"]),
                "timestamp_s": float(r["timestamp_s"]),
                "rel_path": rel_path,
                "path": project_root / rel_path,
            }
        )
    return rows


def box_stats(boxes: np.ndarray, w: int, h: int) -> dict:
    n = len(boxes)
    if n == 0:
        return {"n_cows": 0, "max_iou": 0.0, "max_iomin": 0.0, "edge_boxes": 0, "area_frac": 0.0}
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    max_iou, max_iomin = 0.0, 0.0
    for i in range(n):
        for j in range(i + 1, n):
            x1 = max(boxes[i, 0], boxes[j, 0]); y1 = max(boxes[i, 1], boxes[j, 1])
            x2 = min(boxes[i, 2], boxes[j, 2]); y2 = min(boxes[i, 3], boxes[j, 3])
            inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
            if inter <= 0:
                continue
            union = areas[i] + areas[j] - inter
            max_iou = max(max_iou, inter / union)
            max_iomin = max(max_iomin, inter / min(areas[i], areas[j]))
    edge_boxes = int(
        ((boxes[:, 0] <= 5) | (boxes[:, 1] <= 5) |
         (boxes[:, 2] >= w - 5) | (boxes[:, 3] >= h - 5)).sum()
    )
    return {
        "n_cows": n,
        "max_iou": round(float(max_iou), 4),
        "max_iomin": round(float(max_iomin), 4),
        "edge_boxes": edge_boxes,
        "area_frac": round(float(areas.sum() / (w * h)), 4),
    }


def scan_frames(
    frame_rows: list[dict],
    weights_path: Path,
    out_csv: Path,
    force: bool = False,
    device: int = 1,
    imgsz: int = 1280,
    conf: float = 0.25,
    iou: float = 0.6,
    batch: int = 8,
) -> list[dict]:
    """用奶牛检测器对全部抽帧做场景预筛，结果落盘后可复用。"""
    if out_csv.is_file() and not force:
        print(f"[scan] 复用已有扫描结果 {out_csv}")
        return load_scan(out_csv)
    if not weights_path.is_file():
        raise FileNotFoundError(f"奶牛权重不存在: {weights_path}")

    from ultralytics import YOLO

    model = YOLO(str(weights_path))
    names = getattr(model, "names", {}) or {}
    if len(names) != 1 or 0 not in names:
        raise ValueError(f"预期单类别奶牛权重，实际 {names}")

    rows: list[dict] = []
    for start in range(0, len(frame_rows), batch):
        chunk = frame_rows[start:start + batch]
        results = model.predict(
            [str(p["path"]) for p in chunk],
            imgsz=imgsz, conf=conf, iou=iou, device=device, verbose=False,
        )
        for item, res in zip(chunk, results):
            h, w = res.orig_shape
            boxes = res.boxes.xyxy.cpu().numpy() if res.boxes is not None else np.zeros((0, 4))
            st = box_stats(boxes, w, h)
            rows.append({
                "video": item["video"],
                "frame_index": item["frame_index"],
                "timestamp_s": item["timestamp_s"],
                **st,
            })
        if start % 800 == 0:
            print(f"[scan] {min(start + batch, len(frame_rows))}/{len(frame_rows)}")

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"[scan] 完成，写入 {out_csv}")
    return rows


def load_scan(path: Path) -> list[dict]:
    rows = read_csv(path)
    for r in rows:
        r["frame_index"] = int(r["frame_index"])
        r["timestamp_s"] = float(r["timestamp_s"])
        r["n_cows"] = int(r["n_cows"])
        r["edge_boxes"] = int(r["edge_boxes"])
        r["max_iou"] = float(r["max_iou"])
        r["max_iomin"] = float(r["max_iomin"])
        r["area_frac"] = float(r["area_frac"])
    return rows


# --------------------------------------------------------------------------
# 分层抽样
# --------------------------------------------------------------------------
def _category_scores(r: dict, thr: dict) -> dict:
    n, iomin, edge = r["n_cows"], r["max_iomin"], r["edge_boxes"]
    return {
        "normal": -abs(n - 5) - 2.0 * iomin - 1.5 * edge,
        "crowded": n + 0.4 * edge,
        "adhesion": iomin + 0.02 * n,
        "edge": edge * 3.0 + 0.1 * n,
    }


def _category_ok(cat: str, r: dict, thr: dict) -> bool:
    if cat == "edge":
        return r["edge_boxes"] > 0
    if cat == "adhesion":
        return r["max_iomin"] >= thr["iomin"]
    if cat == "crowded":
        return r["n_cows"] >= thr["n_cows"]
    return True


def select_samples(
    scan_rows: list[dict],
    videos: list[str],
    per_video: int = PER_VIDEO_DEFAULT,
    quotas: dict[str, int] | None = None,
    seed: int = 42,
    min_gap_s: float = MIN_GAP_S,
) -> tuple[list[dict], dict]:
    quotas = quotas or QUOTAS_DEFAULT
    by_video: dict[str, list[dict]] = defaultdict(list)
    for r in scan_rows:
        by_video[r["video"]].append(r)

    random.seed(seed)
    summary: dict[str, dict] = {}
    picked_all: list[dict] = []

    cat_list: list[str] = []
    for cat, k in quotas.items():
        cat_list.extend([cat] * k)
    random.shuffle(cat_list)

    for video in videos:
        vrows = sorted(by_video.get(video, []), key=lambda x: x["timestamp_s"])
        if not vrows:
            raise ValueError(f"扫描结果中缺少视频 {video}")
        n_cows_arr = np.array([r["n_cows"] for r in vrows])
        iomin_arr = np.array([r["max_iomin"] for r in vrows])
        thr = {
            "n_cows": max(6, int(np.percentile(n_cows_arr, 70))),
            "iomin": max(0.10, float(np.percentile(iomin_arr, 80))),
        }

        t0, t1 = vrows[0]["timestamp_s"], vrows[-1]["timestamp_s"]
        edges = np.linspace(t0, t1, per_video + 1)
        picked: list[dict] = []
        picked_ts: list[float] = []

        for i in range(per_video):
            lo, hi = edges[i], edges[i + 1]
            bin_rows = [r for r in vrows if lo <= r["timestamp_s"] < hi]
            if not bin_rows:
                bin_rows = [min(vrows, key=lambda r: abs(r["timestamp_s"] - (lo + hi) / 2))]
            cat = cat_list[i % len(cat_list)]

            chosen = None
            for cand_cat in [cat, "crowded", "adhesion", "edge", "normal"]:
                pool = [r for r in bin_rows if _category_ok(cand_cat, r, thr)]
                pool = [r for r in pool
                        if all(abs(r["timestamp_s"] - t) >= min_gap_s for t in picked_ts)]
                if pool:
                    best = max(pool, key=lambda r: _category_scores(r, thr)[cand_cat])
                    chosen = (best, cand_cat)
                    break
            if chosen is None:
                pool = [r for r in bin_rows
                        if all(abs(r["timestamp_s"] - t) >= 5.0 for t in picked_ts)] or bin_rows
                best = min(pool, key=lambda r: min((abs(r["timestamp_s"] - t) for t in picked_ts), default=0))
                chosen = (best, "normal")

            row, used_cat = chosen
            picked.append({"row": row, "cat": used_cat, "requested": cat})
            picked_ts.append(row["timestamp_s"])

        picked.sort(key=lambda x: x["row"]["frame_index"])
        counter = Counter(item["cat"] for item in picked)
        summary[video] = {
            "selected": len(picked),
            "time_range_s": [round(t0, 1), round(t1, 1)],
            "thresholds": thr,
            "category_counts": dict(counter),
            "avg_n_cows_pred": round(float(np.mean([p["row"]["n_cows"] for p in picked])), 2),
        }
        print(f"{video}: 选 {len(picked)} 张 -> {dict(counter)}")

        for item in picked:
            picked_all.append({**item, "video": video})

    return picked_all, summary


def build_manifest_rows(
    picked: list[dict],
    project_root: Path,
    out_dir: Path,
    dry_run: bool = False,
) -> list[dict]:
    """把选中的帧映射为清单行，并在非 dry-run 时建立硬链接。"""
    images_dir = out_dir / "images"
    if not dry_run:
        images_dir.mkdir(parents=True, exist_ok=True)

    def _rel(p: Path) -> str:
        try:
            return p.relative_to(project_root).as_posix()
        except ValueError:
            return str(p)

    manifest: list[dict] = []
    for i, item in enumerate(sorted(picked, key=lambda x: (x["video"], x["row"]["frame_index"])), 1):
        r = item["row"]
        video, frame = item["video"], r["frame_index"]
        src = project_root / r["rel_path"]
        if not src.is_file():
            raise FileNotFoundError(f"源图缺失: {src}")
        name = f"{video}_f{frame:06d}.jpg"
        dst = images_dir / name
        if not dry_run and not dst.exists():
            try:
                os.link(src, dst)          # 同盘硬链接，不额外占空间
            except OSError:
                shutil.copy2(src, dst)

        cat = item["cat"]
        reason = (
            f"{CATEGORY_CN[cat]}; 检测到 {r['n_cows']} 头, "
            f"最大重叠度 {r['max_iomin']:.2f}, 边缘框 {r['edge_boxes']}"
        )
        if item["requested"] != cat:
            reason += f"（原配额 {CATEGORY_CN[item['requested']]} 无合适候选，回退）"

        manifest.append({
            "sample_id": f"{i:04d}",
            "video": video,
            "frame_index": frame,
            "timestamp_s": round(r["timestamp_s"], 2),
            "src_image": _rel(src),
            "dst_image": _rel(dst),
            "category": cat,
            "category_cn": CATEGORY_CN[cat],
            "requested_category": item["requested"],
            "prescreen_reason": reason,
            "n_cows_pred": r["n_cows"],
            "max_iomin_pred": r["max_iomin"],
            "max_iou_pred": r["max_iou"],
            "edge_boxes_pred": r["edge_boxes"],
            "area_frac_pred": r["area_frac"],
            "label_status": "unlabeled",
        })
    return manifest


# --------------------------------------------------------------------------
# 标注材料（缩略图 / 总览拼图 / 浏览面板）
# --------------------------------------------------------------------------
THUMB_W = 480
SHEET_COLS, SHEET_ROWS = 10, 5
SHEET_CELL_W, SHEET_CELL_H, SHEET_CAP_H = 384, 216, 26


def build_preview(manifest_path: Path, preview_dir: Path, project_root: Path) -> Path:
    rows = read_csv(manifest_path)
    thumbs = preview_dir / "thumbs"
    thumbs.mkdir(parents=True, exist_ok=True)
    by_video: dict[str, list[dict]] = defaultdict(list)

    for r in rows:
        src = project_root / r["dst_image"]
        img = cv2.imread(str(src), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"无法读取 {src}")
        h, w = img.shape[:2]
        th = int(round(h * THUMB_W / w))
        thumb = cv2.resize(img, (THUMB_W, th), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(thumbs / f"{r['sample_id']}.jpg"), thumb, [cv2.IMWRITE_JPEG_QUALITY, 82])
        by_video[r["video"]].append(r)

    for video, vrows in sorted(by_video.items()):
        vrows = sorted(vrows, key=lambda x: int(x["frame_index"]))
        canvas = np.full(
            (SHEET_ROWS * (SHEET_CELL_H + SHEET_CAP_H), SHEET_COLS * SHEET_CELL_W, 3),
            40, dtype="uint8",
        )
        for idx, r in enumerate(vrows[: SHEET_COLS * SHEET_ROWS]):
            img = cv2.imread(str(project_root / r["dst_image"]), cv2.IMREAD_COLOR)
            cell = cv2.resize(img, (SHEET_CELL_W, SHEET_CELL_H), interpolation=cv2.INTER_AREA)
            rr, cc = divmod(idx, SHEET_COLS)
            y0 = rr * (SHEET_CELL_H + SHEET_CAP_H)
            x0 = cc * SHEET_CELL_W
            canvas[y0:y0 + SHEET_CELL_H, x0:x0 + SHEET_CELL_W] = cell
            cap = f"{r['sample_id']} f{r['frame_index']} {float(r['timestamp_s']):.0f}s {r['category'][:5]}"
            cv2.putText(canvas, cap, (x0 + 4, y0 + SHEET_CELL_H + 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (240, 240, 240), 1, cv2.LINE_AA)
        cv2.imwrite(str(preview_dir / f"contact_{video}.jpg"), canvas, [cv2.IMWRITE_JPEG_QUALITY, 85])

    cards = []
    for r in rows:
        cards.append(
            f'<a class="card" data-video="{html.escape(r["video"])}" '
            f'data-cat="{html.escape(r["category"])}" '
            f'href="../images/{html.escape(Path(r["dst_image"]).name)}" target="_blank">'
            f'<img loading="lazy" src="thumbs/{r["sample_id"]}.jpg" alt="{r["sample_id"]}">'
            f'<div class="meta"><b>{r["sample_id"]}</b> · {html.escape(r["video"])} · '
            f'f{r["frame_index"]} · {float(r["timestamp_s"]):.0f}s<br>'
            f'<span class="cat {html.escape(r["category"])}">{html.escape(r["category_cn"])}</span>'
            f'<span class="pred">预筛: {r["n_cows_pred"]}头 / 重叠{r["max_iomin_pred"]} / 边缘{r["edge_boxes_pred"]}</span>'
            f'</div></a>'
        )

    cat_buttons = "".join(
        f'<button data-filter-cat="{k}">{v}</button>'
        for k, v in [("all", "全部"), ("normal", "普通"), ("crowded", "拥挤"),
                     ("adhesion", "遮挡/粘连"), ("edge", "边缘截断")]
    )
    vid_buttons = "".join(
        f'<button data-filter-video="{v}">{v}</button>'
        for v in ["all"] + sorted(by_video.keys())
    )

    page = f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<title>CowCrossTime-ReID · 奶牛身体标注抽样面板</title>
<style>
:root {{ --bg:#14161a; --card:#1e2228; --fg:#e8eaed; --sub:#9aa0a6; --acc:#4c8bf5; }}
* {{ box-sizing:border-box; }}
body {{ margin:0; background:var(--bg); color:var(--fg); font:14px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif; }}
header {{ position:sticky; top:0; z-index:9; background:#181b20; padding:12px 18px; border-bottom:1px solid #2a2f36; }}
h1 {{ font-size:16px; margin:0 0 8px; font-weight:600; }}
.filters {{ display:flex; flex-wrap:wrap; gap:6px; margin-bottom:6px; }}
button {{ background:#262b33; color:var(--fg); border:1px solid #333a44; border-radius:6px;
         padding:4px 10px; cursor:pointer; font-size:12px; }}
button.active {{ background:var(--acc); border-color:var(--acc); color:#fff; }}
.hint {{ color:var(--sub); font-size:12px; }}
.grid {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(260px,1fr)); gap:12px; padding:14px; }}
.card {{ background:var(--card); border:1px solid #2a2f36; border-radius:8px; overflow:hidden;
        color:inherit; text-decoration:none; display:block; }}
.card img {{ width:100%; display:block; aspect-ratio:16/9; object-fit:cover; background:#000; }}
.meta {{ padding:8px 10px; font-size:12px; color:var(--sub); }}
.meta b {{ color:var(--fg); }}
.cat {{ display:inline-block; padding:1px 6px; border-radius:4px; margin-right:6px;
       background:#2c3340; color:#cdd3da; }}
.cat.crowded {{ background:#4a2f12; color:#ffb86b; }}
.cat.adhesion {{ background:#3b2140; color:#e0a3ff; }}
.cat.edge {{ background:#1f3a4a; color:#7fd4ff; }}
.cat.normal {{ background:#22342a; color:#8fe0a8; }}
.pred {{ color:#6f7681; }}
#count {{ color:var(--sub); font-weight:400; }}
</style></head>
<body>
<header>
  <h1>奶牛身体标注抽样面板　<span id="count"></span></h1>
  <div class="filters">{cat_buttons}</div>
  <div class="filters">{vid_buttons}</div>
  <div class="hint">场景标签为检测器预筛分层，仅用于抽样，不是标注真值；标注时请以画面实际内容为准。点击图片查看原图。</div>
</header>
<div class="grid" id="grid">{''.join(cards)}</div>
<script>
let cat='all', vid='all';
const cards=[...document.querySelectorAll('.card')];
function apply(){{
  let n=0;
  cards.forEach(c=>{{
    const ok=(cat==='all'||c.dataset.cat===cat)&&(vid==='all'||c.dataset.video===vid);
    c.style.display=ok?'':'none'; if(ok)n++;
  }});
  document.getElementById('count').textContent=`（${{n}} / ${{cards.length}} 张）`;
}}
document.querySelectorAll('[data-filter-cat]').forEach(b=>b.onclick=()=>{{
  cat=b.dataset.filterCat;
  document.querySelectorAll('[data-filter-cat]').forEach(x=>x.classList.toggle('active',x===b));
  apply();
}});
document.querySelectorAll('[data-filter-video]').forEach(b=>b.onclick=()=>{{
  vid=b.dataset.filterVideo;
  document.querySelectorAll('[data-filter-video]').forEach(x=>x.classList.toggle('active',x===b));
  apply();
}});
document.querySelector('[data-filter-cat="all"]').classList.add('active');
document.querySelector('[data-filter-video="all"]').classList.add('active');
apply();
</script></body></html>"""

    out = preview_dir / "index.html"
    out.write_text(page, encoding="utf-8")
    return out


def weights_sha256_ok(weights_path: Path, expected: str) -> bool:
    return weights_path.is_file() and sha256_file(weights_path) == expected
