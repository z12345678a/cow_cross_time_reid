"""数据集完整性审计（只读）。

数据源唯一：data/manifests/images_manifest.csv + data/images/
不读取任何旧项目路径，不修改图片、清单或数据集注册表。
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import yaml

from cow_reid.utils.config import Config
from cow_reid.data.manifest import dataset_fingerprint, read_csv

EXPECTED_W, EXPECTED_H = 2560, 1440
EXPECTED_FPS = 25


def digest_file(path: Path, chunk_size: int = 1 << 22) -> tuple[str, str]:
    """单次读取同时计算 MD5 与 SHA256。"""
    md5 = hashlib.md5()
    sha = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(chunk_size), b""):
            md5.update(block)
            sha.update(block)
    return md5.hexdigest(), sha.hexdigest()


def read_manifest(path: Path) -> list[dict]:
    rows = []
    for r in read_csv(path):
        rows.append(
            {
                "video": r["video"],
                "frame_index": int(r["frame_index"]),
                "timestamp_s": float(r["timestamp_s"]),
                "split": r.get("split", ""),
                "rel_path": r["rel_path"],
                "sha256": r.get("sha256", ""),
                "size_bytes": int(r["size_bytes"]) if r.get("size_bytes") else None,
            }
        )
    return rows


def read_dataset_splits(cfg: Config) -> dict[str, str]:
    split_of: dict[str, str] = {}
    for split, names in cfg.get("splits").items():
        for name in names:
            split_of[name] = split
    return split_of


def read_registry(path: Path | None) -> dict:
    if path is None or not path.is_file():
        return {}
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def run_audit(
    project_root: Path,
    manifest_path: Path,
    images_root: Path,
    dataset_cfg: Config,
    registry_path: Path | None = None,
    out_csv: Path | None = None,
    out_json: Path | None = None,
    verify_sha256: bool = True,
    compute_digest: bool = True,
) -> tuple[list[dict], dict]:
    """执行审计，返回 (逐图记录, 汇总)。不写任何输入文件。"""
    rows = read_manifest(manifest_path)
    if not rows:
        raise ValueError(f"清单为空: {manifest_path}")

    split_of = read_dataset_splits(dataset_cfg)
    registry = read_registry(registry_path)

    problems: list[str] = []
    warnings: list[str] = []
    audit_rows: list[dict] = []
    md5_map: dict[tuple[str, str], list[str]] = defaultdict(list)
    nlink_counter: Counter = Counter()
    per_video_disk: Counter = Counter()
    per_video_rows: Counter = Counter()

    for idx, r in enumerate(rows, 1):
        video, frame = r["video"], r["frame_index"]
        if idx % 500 == 0 or idx == len(rows):
            print(f"[audit] {idx}/{len(rows)}", flush=True)
        per_video_rows[video] += 1
        split = split_of.get(video, "")
        if not split:
            problems.append(f"{video}: 不在 datasets/cows_2026.yaml 的视频列表中")
        elif r["split"] and r["split"] != split:
            problems.append(f"{video}/{frame}: 清单 split={r['split']} 与数据集配置 {split} 不一致")

        img_path = project_root / r["rel_path"]
        exists = img_path.is_file()
        readable = False
        w = h = 0
        size_bytes = 0
        nlink = 0
        sha_ok = None
        md5 = ""

        if exists:
            st = img_path.stat()
            size_bytes = st.st_size
            nlink = st.st_nlink
            nlink_counter[nlink] += 1
            per_video_disk[video] += 1
            if r["size_bytes"] is not None and size_bytes != r["size_bytes"]:
                problems.append(f"{video}/{frame}: 文件大小与清单不一致 {size_bytes} != {r['size_bytes']}")

            img = cv2.imread(str(img_path), cv2.IMREAD_REDUCED_COLOR_4)
            if img is not None:
                readable = True
                h, w = img.shape[0] * 4, img.shape[1] * 4
            else:
                problems.append(f"{video}/{frame}: 图片无法解码")

            if compute_digest:
                md5, sha = digest_file(img_path)
                md5_map[(video, md5)].append(f"frame_{frame:06d}.jpg")
                if verify_sha256:
                    sha_ok = sha == r["sha256"]
                    if not sha_ok:
                        problems.append(f"{video}/{frame}: SHA256 与清单不一致")
        else:
            problems.append(f"{video}/{frame}: 清单记录但磁盘缺失 {r['rel_path']}")

        name_ok = img_path.name == f"frame_{frame:06d}.jpg"
        if not name_ok:
            problems.append(f"{video}/{frame}: 文件名与帧号不匹配 {img_path.name}")

        ts_dev = r["timestamp_s"] - frame / EXPECTED_FPS
        ts_ok = abs(ts_dev) <= 5.0
        if not ts_ok:
            problems.append(f"{video}/{frame}: 时间戳偏差 {ts_dev:+.3f}s 超过 5s")
        elif abs(ts_dev) > 1.0:
            warnings.append(f"{video}/{frame}: 时间戳偏差 {ts_dev:+.3f}s")

        if readable and (w != EXPECTED_W or h != EXPECTED_H):
            problems.append(f"{video}/{frame}: 分辨率 {w}x{h} 非 {EXPECTED_W}x{EXPECTED_H}")

        if nlink > 2:
            warnings.append(f"{video}/{frame}: nlink={nlink}（仅允许 1 或标注工作区的 2）")

        audit_rows.append(
            {
                "video": video,
                "frame_index": frame,
                "timestamp_seconds": r["timestamp_s"],
                "timestamp_dev_s": round(ts_dev, 4),
                "split": split,
                "file_name": img_path.name,
                "rel_path": r["rel_path"],
                "exists": int(exists),
                "readable": int(readable),
                "width": w,
                "height": h,
                "size_bytes": size_bytes,
                "nlink": nlink,
                "sha256_ok": "" if sha_ok is None else int(sha_ok),
                "md5": md5,
                "name_ok": int(name_ok),
                "timestamp_ok": int(ts_ok),
            }
        )

    # 视频级数量：清单 vs 磁盘实际（只统计清单涉及的视频）
    disk_counts: Counter = Counter()
    for video in per_video_rows:
        vdir = images_root / video
        disk_counts[video] = sum(1 for _ in vdir.glob("*.jpg")) if vdir.is_dir() else 0
    count_mismatch = {
        v: {"manifest": per_video_rows[v], "disk": disk_counts[v]}
        for v in per_video_rows
        if per_video_rows[v] != disk_counts[v]
    }
    for v, c in count_mismatch.items():
        problems.append(f"{v}: 清单 {c['manifest']} 张 / 磁盘 {c['disk']} 张 不一致")

    duplicate_groups = {k: v for k, v in md5_map.items() if len(v) > 1}
    for (video, md5), names in duplicate_groups.items():
        problems.append(f"{video}: 完全重复图片 {len(names)} 张 {names[:3]} (md5={md5[:8]})")

    fingerprint = dataset_fingerprint((r["rel_path"], r["sha256"]) for r in rows)
    registry_fingerprint = (registry.get("dataset") or {}).get("fingerprint_sha256")
    fingerprint_match = registry_fingerprint == fingerprint if registry_fingerprint else None
    if fingerprint_match is False:
        problems.append("重算数据集指纹与 dataset_registry.yaml 不一致")

    registry_count = (registry.get("dataset") or {}).get("image_count")
    if registry_count is not None and registry_count != len(rows):
        problems.append(f"清单条数 {len(rows)} 与注册表 image_count {registry_count} 不一致")

    summary = {
        "manifest": str(manifest_path),
        "registry": str(registry_path) if registry_path else None,
        "images_root": str(images_root),
        "verify_sha256": verify_sha256,
        "compute_digest": compute_digest,
        "total_records": len(rows),
        "videos": {
            v: {
                "manifest": per_video_rows[v],
                "disk": disk_counts[v],
                "split": split_of.get(v, ""),
            }
            for v in sorted(per_video_rows)
        },
        "split_counts": dict(Counter(split_of.get(r["video"], "") for r in rows)),
        "nlink_distribution": {str(k): v for k, v in sorted(nlink_counter.items())},
        "fingerprint_recomputed": fingerprint,
        "fingerprint_registry": registry_fingerprint,
        "fingerprint_match": fingerprint_match,
        "n_duplicate_groups": len(duplicate_groups) if compute_digest else None,
        "n_problems": len(problems),
        "problems": problems[:200],
        "n_warnings": len(warnings),
        "warnings": warnings[:200],
    }

    if out_csv is not None:
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        import csv as _csv

        with out_csv.open("w", encoding="utf-8-sig", newline="") as f:
            writer = _csv.DictWriter(f, fieldnames=list(audit_rows[0].keys()))
            writer.writeheader()
            writer.writerows(audit_rows)
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    return audit_rows, summary
