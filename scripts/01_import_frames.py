#!/usr/bin/env python3
"""P2：将历史抽帧真实复制到项目内，并生成清单、校验和与数据注册表。

原则
  - 只复制，不移动、不修改源文件；源目录全程只读
  - 目标文件为真实副本（copy2），禁止软链接/硬链接
  - 已存在且 SHA256 一致的文件跳过，不一致则报冲突、不覆盖
  - 复制后逐张校验 SHA256 与 st_nlink == 1
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import yaml  # noqa: E402

from cow_reid.config import load_config  # noqa: E402
from cow_reid.io.manifest import (  # noqa: E402
    dataset_fingerprint,
    read_csv,
    sha256_file,
    write_csv,
    write_sha256sums,
)


def human_gb(n: int) -> str:
    return f"{n / 1024 ** 3:.2f} GiB"


def nearest_existing_parent(p: Path) -> Path:
    cur = p
    while not cur.exists():
        if cur.parent == cur:
            break
        cur = cur.parent
    return cur


def build_split_map() -> tuple[dict[str, str], list[str], dict[str, list[str]]]:
    cfg = load_config("configs/datasets/cows_2026.yaml")
    splits = {k: list(v) for k, v in cfg.get("splits").items()}
    split_of: dict[str, str] = {}
    for split, names in splits.items():
        for n in names:
            split_of[n] = split
    return split_of, list(cfg.get("videos").keys()), splits


def main() -> int:
    ap = argparse.ArgumentParser(description="复制历史抽帧到项目内并生成数据清单")
    ap.add_argument("--source-frames", required=True, help="源 frames 根目录（只读）")
    ap.add_argument("--metadata", default=None, help="默认 <source>/frames_metadata.csv")
    ap.add_argument("--audit", default=str(PROJECT_ROOT / "data/manifests/frames_audit.csv"),
                    help="用于补充宽高信息的审计表，可缺省")
    ap.add_argument("--dest", default=None, help="默认 <DATA_ROOT>/images")
    ap.add_argument("--manifest", default=str(PROJECT_ROOT / "data/manifests/images_manifest.csv"))
    ap.add_argument("--checksums", default=str(PROJECT_ROOT / "data/manifests/checksums/images_sha256.txt"))
    ap.add_argument("--registry", default=str(PROJECT_ROOT / "data/manifests/dataset_registry.yaml"))
    ap.add_argument("--limit", type=int, default=0, help="仅处理前 N 张（调试用，会跳过全量数量校验）")
    args = ap.parse_args()

    t0 = time.time()
    src_root = Path(args.source_frames).resolve()
    if not src_root.is_dir():
        print(f"[ERROR] 源目录不存在: {src_root}", file=sys.stderr)
        return 2

    meta_path = Path(args.metadata) if args.metadata else src_root / "frames_metadata.csv"
    if not meta_path.is_file():
        print(f"[ERROR] 元数据不存在: {meta_path}", file=sys.stderr)
        return 2

    dest_root = Path(args.dest).resolve() if args.dest else load_config(
        "configs/core/project.yaml").data_root / "images"

    # ---------- 读取元数据 ----------
    meta_rows = read_csv(meta_path)
    split_of, video_order, splits = build_split_map()
    order_idx = {v: i for i, v in enumerate(video_order)}

    audit_wh: dict[tuple[str, int], tuple[str, str]] = {}
    audit_path = Path(args.audit)
    if audit_path.is_file():
        for r in read_csv(audit_path):
            audit_wh[(r["video"], int(r["frame_index"]))] = (r.get("width", ""), r.get("height", ""))

    records = []
    unknown_videos = Counter()
    for r in meta_rows:
        video = r["video_name"].replace(".mp4", "")
        frame = int(r["frame_index"])
        src = Path(r["image_path"])
        if video not in split_of:
            unknown_videos[video] += 1
            continue
        if not src.is_file():
            print(f"[ERROR] 源图缺失: {src}", file=sys.stderr)
            return 2
        records.append({"video": video, "frame": frame, "ts": float(r["timestamp_seconds"]), "src": src})

    records.sort(key=lambda x: (order_idx[x["video"]], x["frame"]))
    if args.limit:
        records = records[: args.limit]

    # ---------- 空间预检 ----------
    need = sum(x["src"].stat().st_size for x in records)
    dest_parent = nearest_existing_parent(dest_root)
    free = shutil.disk_usage(dest_parent).free
    margin = need * 0.05
    print(f"[preflight] 源图片 {len(records)} 张，需 {human_gb(need)}，"
          f"预留 5% 后 {human_gb(need + margin)}")
    print(f"[preflight] 目标盘 {dest_parent} 可用 {human_gb(free)}")
    if free < need + margin:
        print("[ABORT] 磁盘空间不足，已停止，未复制任何文件", file=sys.stderr)
        return 2

    # ---------- 复制与校验 ----------
    dest_root.mkdir(parents=True, exist_ok=True)
    manifest_rows: list[dict] = []
    checksum_entries: list[tuple[str, str]] = []
    conflicts: list[str] = []
    copied = reused = 0
    do_count_check = args.limit == 0

    for i, rec in enumerate(records, 1):
        video, frame, src = rec["video"], rec["frame"], rec["src"]
        rel = f"{video}/{src.name}"
        dst = dest_root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)

        src_size = src.stat().st_size
        src_sha = sha256_file(src)

        if dst.exists():
            if dst.stat().st_size != src_size:
                conflicts.append(f"{rel}: 已存在但大小不同 ({dst.stat().st_size} != {src_size})")
                continue
            if sha256_file(dst) != src_sha:
                conflicts.append(f"{rel}: 已存在但 SHA256 不一致")
                continue
            reused += 1
        else:
            tmp = dst.with_name(dst.name + ".part")
            if tmp.exists():
                tmp.unlink()
            shutil.copy2(src, tmp)
            os.replace(tmp, dst)
            if sha256_file(dst) != src_sha:
                conflicts.append(f"{rel}: 复制后 SHA256 校验失败")
                continue
            copied += 1

        w, h = audit_wh.get((video, frame), ("", ""))
        manifest_rows.append({
            "video": video,
            "frame_index": frame,
            "timestamp_s": round(rec["ts"], 3),
            "split": split_of[video],
            "rel_path": f"data/images/{rel}",
            "sha256": src_sha,
            "size_bytes": src_size,
            "width": w,
            "height": h,
            "origin_project": src_root.parent.name,
            "origin_path": str(src),
            "origin_name": src.name,
        })
        checksum_entries.append((f"data/images/{rel}", src_sha))

        if i % 500 == 0 or i == len(records):
            print(f"[copy] {i}/{len(records)}  新建 {copied}  复用 {reused}  冲突 {len(conflicts)}")

    # ---------- 后校验 ----------
    print("[verify] 检查 st_nlink == 1 ...")
    hardlinked = [r["rel_path"] for r in manifest_rows
                  if (PROJECT_ROOT / r["rel_path"]).stat().st_nlink != 1]

    counts_meta = Counter(r["video"] for r in records)
    counts_dest = Counter({v: len(list((dest_root / v).glob("*.jpg"))) for v in counts_meta})
    count_mismatch = {v: (counts_meta[v], counts_dest[v])
                      for v in counts_meta if counts_meta[v] != counts_dest[v]}

    if do_count_check:
        expected_total = len(meta_rows) - sum(unknown_videos.values())
        if len(manifest_rows) != expected_total:
            count_mismatch["__total__"] = (expected_total, len(manifest_rows))

    # ---------- 写出产物 ----------
    manifest_rows.sort(key=lambda r: (order_idx[r["video"]], r["frame_index"]))
    write_csv(args.manifest, manifest_rows)
    write_sha256sums(args.checksums, checksum_entries)

    fingerprint = dataset_fingerprint((r["rel_path"], r["sha256"]) for r in manifest_rows)
    per_video = {
        v: {
            "count": counts_dest.get(v, 0),
            "bytes": sum(r["size_bytes"] for r in manifest_rows if r["video"] == v),
            "split": split_of[v],
        }
        for v in video_order if counts_dest.get(v, 0)
    }
    registry = {
        "dataset": {
            "name": "cows_2026",
            "version": "v1",
            "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "image_count": len(manifest_rows),
            "total_bytes": sum(r["size_bytes"] for r in manifest_rows),
            "total_human": human_gb(sum(r["size_bytes"] for r in manifest_rows)),
            "fingerprint_sha256": fingerprint,
            "resolution": [2560, 1440],
            "fps": 25,
            "split_rule": "按视频日期划分，禁止帧级随机划分",
            "splits": splits,
            "videos": per_video,
            "source": {
                "project": src_root.parent.name,
                "frames_root": str(src_root),
                "metadata": str(meta_path),
                "copy_mode": "shutil.copy2",
                "source_readonly": True,
            },
            "artifacts": {
                "manifest": str(Path(args.manifest).relative_to(PROJECT_ROOT)),
                "checksums": str(Path(args.checksums).relative_to(PROJECT_ROOT)),
            },
            "import": {
                "tool": "scripts/01_import_frames.py",
                "tool_sha256": sha256_file(__file__),
                "python": sys.version.split()[0],
                "verified": "sha256_per_file",
                "nlink_check": "passed" if not hardlinked else "FAILED",
            },
        }
    }
    Path(args.registry).parent.mkdir(parents=True, exist_ok=True)
    with Path(args.registry).open("w", encoding="utf-8") as f:
        yaml.safe_dump(registry, f, allow_unicode=True, sort_keys=False)

    # ---------- 汇报 ----------
    print("\n========== 结果 ==========")
    print(f"清单条目: {len(manifest_rows)}  新建: {copied}  复用: {reused}  冲突: {len(conflicts)}")
    print(f"硬链接文件: {len(hardlinked)}")
    print(f"数量不一致: {count_mismatch if count_mismatch else '无'}")
    print(f"未知视频元数据: {dict(unknown_videos) if unknown_videos else '无'}")
    print(f"指纹: {fingerprint}")
    print(f"耗时: {time.time() - t0:.1f}s")
    if conflicts:
        print("\n冲突明细(前 20):")
        for c in conflicts[:20]:
            print("  -", c)

    return 1 if (conflicts or hardlinked or count_mismatch or unknown_videos) else 0


if __name__ == "__main__":
    raise SystemExit(main())
