#!/usr/bin/env python3
"""只读图像质量审计：分辨率、大小、SHA256、inode 与 JPEG 量化表。

不修改、不重编码、不覆盖任何图片；结果输出到 outputs/00_audit/。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import statistics
from collections import defaultdict
from pathlib import Path

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_IMAGES = PROJECT_ROOT / "data/images"
WS_IMAGES = PROJECT_ROOT / "data/annotations/cow_body/v1/images"
MANIFEST = PROJECT_ROOT / "data/manifests/images_manifest.csv"
OUT_DIR = PROJECT_ROOT / "outputs/00_audit"
SEED = 20261202
VIDEOS = ["9_25", "9_26", "9_27", "9_28", "9_29", "11_2", "11_3"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def read_manifest() -> list[dict]:
    import csv
    with MANIFEST.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def read_task_keys() -> set[tuple[str, int]]:
    """350 张标注工作区内的 (video, frame) 集合。"""
    import csv
    path = PROJECT_ROOT / "data/annotations/cow_body/v1/task_manifest.csv"
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return {(r["video"], int(r["frame_index"])) for r in csv.DictReader(f)}


def probe(path: Path) -> dict:
    with Image.open(path) as im:
        w, h = im.size
        fmt = im.format
        qt = im.quantization or {}
        luma = list(qt.get(0, []))[:8]
    st = path.stat()
    return {"width": w, "height": h, "format": fmt, "bytes": st.st_size,
            "inode": st.st_ino, "nlink": st.st_nlink, "luma_q8": luma}


def pick_samples(rows: list[dict]) -> list[dict]:
    rng = random.Random(SEED)
    by_video: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_video[r["video"]].append(r)
    picked = []
    for v in VIDEOS:
        picked.append(rng.choice(by_video[v]))
    chosen = {(r["video"], int(r["frame_index"])) for r in picked}
    pool = [r for r in rows if (r["video"], int(r["frame_index"])) not in chosen]
    picked.extend(rng.sample(pool, 3))
    return picked


def main() -> int:
    ap = argparse.ArgumentParser(description="只读图像质量审计")
    ap.add_argument("--sample", type=int, default=10)
    args = ap.parse_args()

    rows = read_manifest()
    manifest_sha = {(r["video"], int(r["frame_index"])): r["sha256"] for r in rows}

    sample_pool = [r for r in rows if (r["video"], int(r["frame_index"])) in read_task_keys()]
    samples = pick_samples(sample_pool)
    print("== 抽样 10 张（来自 350 张标注集，seed=%d，覆盖 7 个视频） ==" % SEED)
    print(f"{'video':<6}{'frame':>8}{'分辨率':>12}{'字节':>10}  {'data==源':<9}{'ws==data':<9}{'inode同':<8}{'lumaQ前4'}")
    sample_rows = []
    problems = []
    for r in samples:
        v, fr = r["video"], int(r["frame_index"])
        p_data = PROJECT_ROOT / r["rel_path"]
        p_src = Path(r["origin_path"])
        p_ws = WS_IMAGES / f"{v}_f{fr:06d}.jpg"
        pd, ps, pw = probe(p_data), probe(p_src), probe(p_ws)
        sd, ss, sw = sha256(p_data), sha256(p_src), sha256(p_ws)
        eq_src = sd == ss
        eq_ws = sd == sw
        inode_ok = pd["inode"] == pw["inode"] and pw["nlink"] == 2
        manifest_ok = manifest_sha[(v, fr)] == sd
        if not (eq_src and eq_ws and inode_ok and manifest_ok):
            problems.append(f"{v} {fr}: src={eq_src} ws={eq_ws} inode={inode_ok} manifest={manifest_ok}")
        line = (f"{v:<6}{fr:>8}{pd['width']}x{pd['height']:<7}{pd['bytes']:>10}  "
                f"{str(eq_src):<9}{str(eq_ws):<9}{str(inode_ok):<8}{pd['luma_q8'][:4]}")
        print(line)
        sample_rows.append({"video": v, "frame": fr, "width": pd["width"], "height": pd["height"],
                            "bytes": pd["bytes"], "sha_data": sd, "sha_src": ss, "sha_ws": sw,
                            "src_equal": eq_src, "ws_equal": eq_ws, "inode_equal": inode_ok,
                            "manifest_equal": manifest_ok, "luma_q8": pd["luma_q8"]})

    # 全部 4898 张的分辨率与大小分布
    print("\n== 数据集分布（data/images，4898 张） ==")
    dist: dict[tuple, int] = defaultdict(int)
    sizes: dict[str, list[int]] = defaultdict(list)
    bad = []
    for r in rows:
        p = PROJECT_ROOT / r["rel_path"]
        with Image.open(p) as im:
            res = im.size
        dist[res] += 1
        sizes[r["video"]].append(p.stat().st_size)
        if res != (2560, 1440):
            bad.append(f"{r['rel_path']} {res[0]}x{res[1]}")
    for res, n in dist.items():
        print(f"  {res[0]}x{res[1]}: {n} 张")
    if bad:
        print(f"  非 2560x1440: {len(bad)} 张 -> {bad[:5]}")

    print(f"\n{'video':<6}{'张数':>5}{'最小字节':>11}{'中位字节':>11}{'最大字节':>11}")
    all_sizes = []
    for v in VIDEOS:
        s = sizes[v]
        all_sizes += s
        print(f"{v:<6}{len(s):>5}{min(s):>11}{int(statistics.median(s)):>11}{max(s):>11}")
    print(f"{'合计':<6}{len(all_sizes):>5}{min(all_sizes):>11}"
          f"{int(statistics.median(all_sizes)):>11}{max(all_sizes):>11}")

    # 350 张工作区
    print("\n== 标注工作区分布（350 张） ==")
    ws = sorted(WS_IMAGES.glob("*.jpg"))
    ws_dist: dict[tuple, int] = defaultdict(int)
    ws_sizes = []
    ws_bad_link = []
    for p in ws:
        with Image.open(p) as im:
            ws_dist[im.size] += 1
        ws_sizes.append(p.stat().st_size)
        if p.stat().st_nlink != 2:
            ws_bad_link.append(p.name)
    for res, n in ws_dist.items():
        print(f"  {res[0]}x{res[1]}: {n} 张")
    print(f"  字节: 最小 {min(ws_sizes)} / 中位 {int(statistics.median(ws_sizes))} / 最大 {max(ws_sizes)}")
    print(f"  nlink!=2: {len(ws_bad_link)}")

    # 缩略图（解释“模糊”观感来源）
    thumbs = sorted((PROJECT_ROOT / "data/annotations/cow_body_val/preview/thumbs").glob("*.jpg"))
    if thumbs:
        with Image.open(thumbs[0]) as im:
            print(f"\n== 预览缩略图 ==\n  数量 {len(thumbs)}，尺寸 {im.size[0]}x{im.size[1]}，"
                  f"平均 {int(statistics.mean(t.stat().st_size for t in thumbs))} B")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / "image_quality_audit.json"
    out.write_text(json.dumps({
        "seed": SEED,
        "samples": sample_rows,
        "dataset_resolution": {f"{k[0]}x{k[1]}": v for k, v in dist.items()},
        "dataset_bytes": {"min": min(all_sizes), "median": int(statistics.median(all_sizes)),
                          "max": max(all_sizes), "count": len(all_sizes)},
        "workspace_resolution": {f"{k[0]}x{k[1]}": v for k, v in ws_dist.items()},
        "workspace_bytes": {"min": min(ws_sizes), "median": int(statistics.median(ws_sizes)),
                            "max": max(ws_sizes), "count": len(ws_sizes)},
        "workspace_bad_nlink": ws_bad_link,
        "problems": problems,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n结果已保存: {out.relative_to(PROJECT_ROOT)}")
    print(f"异常: {len(problems)} 项" + ("" if not problems else f" -> {problems}"))
    return 0 if not problems else 1


if __name__ == "__main__":
    raise SystemExit(main())
