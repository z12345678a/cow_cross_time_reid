#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把 9_27 已入库样本增量同步到身份图库浏览页（只追加，不改 9_25/9_26）。

A. data/identity_gallery：为每个编号补 crops/masks 链接、per-ear manifest、
   by_observation 目录，并追加 index.csv 行。
B. reports/identity_gallery_visual_check/identity_gallery_viewer.html：由 build_viewer.py 重建。
C. reports/identity_gallery_viewer/viewer_data.js：追加 9_27 图并重算统计。

幂等：image_id 已存在则跳过。
"""

from __future__ import annotations

import csv
import json
import math
import shutil
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import cv2

PROJ = Path("/data1/cow_multiview_new/cow_cross_time_reid")
DATA = PROJ / "data"
GALLERY = DATA / "gallery"
IG = DATA / "identity_gallery"
MANIFEST = GALLERY / "gallery_manifest.csv"
IDX = IG / "index.csv"
VJS = PROJ / "reports/identity_gallery_viewer/viewer_data.js"
import argparse

_ap = argparse.ArgumentParser()
_ap.add_argument("--date", default="9_27", help="视频日期，如 9_28")
DATE = _ap.parse_args().date


def rows(p: Path) -> list[dict]:
    with p.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(p: Path, data: list[dict], fields: list[str]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(data)


def rel(p: str) -> str:
    """统一成项目相对路径；兼容历史行里的绝对路径。"""
    if not p:
        return ""
    q = Path(p)
    if q.is_absolute():
        try:
            return str(q.relative_to(PROJ))
        except ValueError:
            return str(q)
    return str(q)


def absp(p: str) -> Path:
    q = Path(p)
    return q if q.is_absolute() else PROJ / q


def pose_of(mask_path: str) -> tuple[str, str]:
    """用 Mask 主轴估计朝向：h 横向 / d 斜向 / v 纵向。"""
    if not mask_path:
        return "未知", ""
    img = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return "未知", ""
    ys, xs = (img > 127).nonzero()
    if len(xs) < 50:
        return "未知", ""
    ang = math.degrees(math.atan2(2 * ((xs - xs.mean()) * (ys - ys.mean())).mean(),
                                  (xs.var() - ys.var()) or 1e-6)) % 180
    if 60 <= ang <= 120:
        return "纵向", f"{ang:.1f}"
    if ang < 30 or ang > 150:
        return "横向", f"{ang:.1f}"
    return "斜向", f"{ang:.1f}"


def main() -> None:
    man = rows(MANIFEST)
    fields = list(man[0].keys())
    idx = rows(IDX)
    idx_fields = list(idx[0].keys())
    exist = {r["image_id"] for r in idx}

    targets = [r for r in man if r["date_label"] == DATE and r["review_status"] == "approved"]
    print(f"{DATE} approved: {len(targets)}，index 现有 {len(idx)} 行")

    per_ear_rows: dict[str, list[dict]] = defaultdict(list)
    obs_rows: dict[str, list[dict]] = defaultdict(list)
    added = 0
    for r in targets:
        iid = r["image_id"]
        if iid in exist:
            continue
        ear = r["ear_id"]
        crop_src = absp(r["crop_path"])
        mask_src = absp(r["mask_path"]) if r["mask_path"] else None
        pose, ang = pose_of(str(mask_src) if mask_src else "")

        # A. 编号目录
        e = IG / ear
        crop_dst = e / "crops" / DATE / f"{iid}.jpg"
        crop_dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(crop_src, crop_dst)
        link_mask = ""
        if mask_src and mask_src.is_file():
            mask_dst = e / "masks" / DATE / f"{iid}.png"
            mask_dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(mask_src, mask_dst)
            link_mask = str(mask_dst.relative_to(IG))

        row = {
            "image_id": iid, "observation_id": r["observation_id"], "date_label": DATE,
            "ear_id": ear, "grade": r["visual_grade"], "review_decision": r["review_decision"],
            "track_id": r["track_id"], "frame_id": r["frame_id"], "video_id": r["video_id"],
            "crop_path": r["crop_path"], "mask_path": r["mask_path"],
            "mask_reliable": "yes" if r["visual_grade"] == "A" else "no",
            "pose_estimate": pose, "pose_angle_deg": ang,
            "crop_sha256": r["crop_sha256"], "mask_sha256": r["mask_sha256"],
            "source_stage3_folder": r["source_stage3_folder"],
            "link_image": str(crop_dst.relative_to(IG)), "link_mask": link_mask,
        }
        per_ear_rows[ear].append(row)
        obs_rows[r["observation_id"]].append(row)
        idx.append(row)
        exist.add(iid)

        # by_observation 目录
        ob = IG / "by_observation" / r["observation_id"]
        (ob / "images").mkdir(parents=True, exist_ok=True)
        shutil.copy2(crop_src, ob / "images" / f"{iid}.jpg")
        added += 1

    # 写 per-ear manifest（追加到已有）
    for ear, rs in per_ear_rows.items():
        p = IG / ear / "manifest.csv"
        old = rows(p) if p.is_file() else []
        old_ids = {x["image_id"] for x in old}
        write_csv(p, old + [x for x in rs if x["image_id"] not in old_ids], idx_fields)
    for ob, rs in obs_rows.items():
        p = IG / "by_observation" / ob / "manifest.csv"
        old = rows(p) if p.is_file() else []
        old_ids = {x["image_id"] for x in old}
        write_csv(p, old + [x for x in rs if x["image_id"] not in old_ids], idx_fields)
    write_csv(IDX, idx, idx_fields)
    print(f"identity_gallery 追加 {added} 行，index 共 {len(idx)} 行")

    # B. 重建可视化检查页
    import subprocess
    import sys
    subprocess.run([sys.executable, str(PROJ / "reports/identity_gallery_visual_check/build_crossdate.py")],
                   check=False, cwd=str(PROJ), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print("visual_check 页已重建")

    # C. 追加 viewer_data.js
    s = VJS.read_text()
    d = json.loads(s[s.index("=") + 1:].strip().rstrip(";"))
    ears = {e["ear"]: e for e in d["ears"]}
    have = {(i["date"], i["id"]) for e in d["ears"] for i in e["images"]}
    prefix = "../../"  # 相对 reports/identity_gallery_viewer/ 回到项目根
    n_add = 0
    q_label = {"A": "A 可靠", "B_crop_only": "B 不可靠", "QUARANTINE": "有干扰"}
    for r in man:
        if r["date_label"] != DATE or r["review_status"] == "dropped":
            continue
        key = (DATE, f"v2|{DATE}|{r['ear_id']}|{r['track_id']}|{r['frame_id']}")
        if key in have:
            continue
        ear = r["ear_id"]
        white_rel = rel(r["masked_white_reference_path"])
        mask_rel = rel(r["mask_path"])
        pose, ang = pose_of(str(absp(mask_rel)) if mask_rel else "")
        im = {
            "ear": ear, "date": DATE, "track": int(r["track_id"]),
            "track_label": f"Track {r['track_id']}", "frame": int(r["frame_id"]),
            "source": "v2", "source_label": "V2 正式",
            "quality": "A" if r["visual_grade"] == "A" else ("B" if r["visual_grade"] == "B_crop_only" else "干扰"),
            "quality_label": q_label.get(r["visual_grade"], "有干扰"),
            "clean": r["visual_grade"] == "A",
            "white": str(absp(white_rel)), "crop": str(absp(rel(r["crop_path"]))),
            "mask": str(absp(mask_rel)) if mask_rel else "",
            "observation": r["observation_id"], "note": r["review_decision"],
            "id": f"v2|{DATE}|{ear}|{r['track_id']}|{r['frame_id']}",
            "angle": float(ang) if ang else None, "pose": pose,
            "src": prefix + white_rel, "cropSrc": prefix + rel(r["crop_path"]),
            "maskSrc": prefix + mask_rel if mask_rel else "",
        }
        if ear not in ears:
            ears[ear] = {"ear": ear, "dates": [], "observations": [], "total": 0, "clean": 0,
                         "a": 0, "b": 0, "legacy": 0, "cleanTracks": 0, "sourceCounts": {},
                         "qualityCounts": {}, "unknown": False, "conflict": False,
                         "pose": {"h": 0, "d": 0, "v": 0}, "poseCoverage": "",
                         "thumb": "", "images": []}
        e = ears[ear]
        e["images"].append(im)
        if im["observation"] not in [o["id"] for o in e["observations"]]:
            e["observations"].append({"id": im["observation"], "date": DATE, "status": "date_confirmed"})
        have.add(key)
        n_add += 1

    # 重算每个编号的统计
    for e in ears.values():
        ims = e["images"]
        e["dates"] = sorted({i["date"] for i in ims})
        e["total"] = len(ims)
        e["clean"] = sum(1 for i in ims if i["clean"])
        e["a"] = sum(1 for i in ims if i["quality"] == "A")
        e["b"] = sum(1 for i in ims if i["quality"] == "B")
        e["legacy"] = sum(1 for i in ims if i["source"] not in ("v2", "stage3"))
        e["cleanTracks"] = len({(i["date"], i["track"]) for i in ims if i["clean"]})
        e["sourceCounts"] = dict(Counter(i["source_label"] for i in ims))
        e["qualityCounts"] = dict(Counter(i["quality_label"] for i in ims))
        e["unknown"] = len(e["dates"]) > 1
        pose = {"h": 0, "d": 0, "v": 0}
        for i in ims:
            if not i["clean"]:
                continue
            if i["pose"] == "横向":
                pose["h"] += 1
            elif i["pose"] == "斜向":
                pose["d"] += 1
            elif i["pose"] == "纵向":
                pose["v"] += 1
        e["pose"] = pose
        e["poseCoverage"] = (f"样本不足（仅 {e['clean']} 张可信）"
                             if e["clean"] < 3 else f"横向 {pose['h']} · 斜向 {pose['d']} · 纵向 {pose['v']}")
        if not e["thumb"] and ims:
            e["thumb"] = ims[0]["src"]

    d["ears"] = sorted(ears.values(), key=lambda x: x["ear"])
    all_imgs = [i for e in d["ears"] for i in e["images"]]
    d["stats"] = {
        "total": len(all_imgs),
        "clean": sum(1 for i in all_imgs if i["clean"]),
        "a": sum(1 for i in all_imgs if i["quality"] == "A"),
        "b": sum(1 for i in all_imgs if i["quality"] == "B"),
        "ears": len(d["ears"]),
        "withImages": sum(1 for e in d["ears"] if e["images"]),
        "withClean": sum(1 for e in d["ears"] if e["clean"] > 0),
        "noImage": sum(1 for e in d["ears"] if not e["images"]),
        "sources": dict(Counter(i["source_label"] for i in all_imgs)),
    }
    VJS.write_text("window.GALLERY_DATA = " + json.dumps(d, ensure_ascii=False, indent=1) + ";\n",
                   encoding="utf-8")
    print(f"viewer_data.js 追加 {n_add} 张，总 {d['stats']['total']} 张 / {d['stats']['ears']} 个编号")

    # D. 重建单文件白底图浏览页（内嵌数据，避免浏览器缓存旧 JS）
    subprocess.run([sys.executable, str(PROJ / "reports/identity_gallery_viewer/build_page.py")],
                   check=False, cwd=str(PROJ), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print("白底图浏览页已重建")

    print(f"完成：{datetime.now().astimezone().isoformat(timespec='seconds')}")


if __name__ == "__main__":
    main()
