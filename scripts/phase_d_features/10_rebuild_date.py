#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""重建某一天（默认 9_28）的图库数据：先撤掉该日期旧行与旧图片，再由 07/08 重新生成。

只影响目标日期；其它日期数据不动。所有被撤下的文件移动到
data/_backup/rebuild_<date>_<时间戳>/，不删除。
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from datetime import datetime
from pathlib import Path

PROJ = Path("/data1/cow_multiview_new/cow_cross_time_reid")
DATA = PROJ / "data"
GALLERY = DATA / "gallery"
IG = DATA / "identity_gallery"
VJS = PROJ / "reports/identity_gallery_viewer/viewer_data.js"


def rows(p: Path) -> list[dict]:
    with p.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(p: Path, data: list[dict], fields: list[str]) -> None:
    with p.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(data)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default="9_28")
    args = ap.parse_args()
    date = args.date
    ym, dd = date.split("_")
    video_date = f"2025-{int(ym):02d}-{int(dd):02d}"
    bak = DATA / "_backup" / f"rebuild_{date}_{datetime.now():%Y%m%dT%H%M%S}"
    bak.mkdir(parents=True, exist_ok=True)
    print(f"备份目录：{bak}")

    # 1. manifest / observations 撤销该日期
    mf = GALLERY / "gallery_manifest.csv"
    m_rows = rows(mf)
    fields = list(m_rows[0].keys())
    keep = [r for r in m_rows if r["date_label"] != date]
    dropped = [r for r in m_rows if r["date_label"] == date]
    write_csv(mf, keep, fields)
    print(f"manifest: 撤销 {len(dropped)} 行，剩 {len(keep)} 行")

    ob = DATA / "identity/identity_observations.csv"
    o_rows = rows(ob)
    o_fields = list(o_rows[0].keys())
    if any("date_label" in r for r in o_rows):
        keep_o = [r for r in o_rows if r.get("date_label") != date]
        write_csv(ob, keep_o, o_fields)
        print(f"observations: 撤销 {len(o_rows) - len(keep_o)} 行，剩 {len(keep_o)} 行")

    # 2. gallery 图片目录
    for sub in ("images", "masks"):
        for d in sorted((GALLERY / sub).glob(f"{video_date}_*")):
            dst = bak / sub / d.name
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(d), str(dst))
            print(f"  移出 {sub}/{d.name}")

    # 3. 隔离区
    quar = DATA / "source_archive" / f"stage3_segmentation_{date}"
    if quar.is_dir():
        dst = bak / "quarantine"
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(quar), str(dst))
        print(f"  移出隔离区 {quar.name}")

    # 4. identity_gallery 索引与链接
    idx = IG / "index.csv"
    i_rows = rows(idx)
    i_fields = list(i_rows[0].keys())
    keep_i = [r for r in i_rows if r["date_label"] != date]
    write_csv(idx, keep_i, i_fields)
    print(f"identity index: 撤销 {len(i_rows) - len(keep_i)} 行，剩 {len(keep_i)} 行")

    for ear_dir in sorted(p for p in IG.iterdir() if p.is_dir() and p.name.isdigit()):
        p = ear_dir / "manifest.csv"
        if p.is_file():
            r = rows(p)
            k = [x for x in r if x["date_label"] != date]
            if len(k) != len(r):
                write_csv(p, k, i_fields)
        for sub in ("crops", "masks"):
            d = ear_dir / sub / date
            if d.is_dir():
                shutil.move(str(d), str(bak / "identity_gallery" / ear_dir.name / sub / date))

    for d in sorted((IG / "by_observation").glob(f"{video_date}_*")):
        dst = bak / "identity_gallery/by_observation" / d.name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(d), str(dst))
    print("identity_gallery 链接已撤销")

    # 5. viewer_data.js 去掉该日期，后续 08 会重新追加
    s = VJS.read_text()
    d = json.loads(s[s.index("=") + 1:].strip().rstrip(";"))
    n0 = sum(len(e["images"]) for e in d["ears"])
    for e in d["ears"]:
        e["images"] = [i for i in e["images"] if i["date"] != date]
    d["ears"] = [e for e in d["ears"] if e["images"]]
    n1 = sum(len(e["images"]) for e in d["ears"])
    d["stats"]["total"] = n1
    VJS.write_text("window.GALLERY_DATA = " + json.dumps(d, ensure_ascii=False, indent=1) + ";\n",
                   encoding="utf-8")
    print(f"viewer_data: 移除 {n0 - n1} 张，剩 {n1} 张")


if __name__ == "__main__":
    main()
