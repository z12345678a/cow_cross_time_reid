#!/usr/bin/env python3
"""03 数据集完整性检查（只读）。

检查对象：data/manifests/images_manifest.csv + data/images/
检查项：清单-磁盘一致性、逐张 SHA256、解码可用性、分辨率、文件名与帧号、
        时间戳自洽、硬链接数、完全重复图片、split 一致性，
        并重算数据集指纹与 data/manifests/dataset_registry.yaml 比对。

不修改、不移动、不删除任何图片与清单；不写数据集注册表。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from cow_reid.config import load_config  # noqa: E402
from cow_reid.datasets.audit import run_audit  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="数据集完整性检查（只读）")
    ap.add_argument("--manifest", default=None, help="默认 <DATA_ROOT>/manifests/images_manifest.csv")
    ap.add_argument("--images-root", default=None, help="默认 <DATA_ROOT>/images")
    ap.add_argument("--registry", default=None, help="默认 <DATA_ROOT>/manifests/dataset_registry.yaml")
    ap.add_argument("--dataset-config", default="configs/datasets/cows_2026.yaml")
    ap.add_argument("--out-dir", default=None, help="默认 outputs/00_audit")
    ap.add_argument("--no-sha256", action="store_true", help="跳过 SHA256 比对（仍计算 MD5 查重）")
    ap.add_argument("--no-hash", action="store_true", help="跳过全部摘要计算（最快，不做重复图检查）")
    args = ap.parse_args()

    project = load_config("configs/core/project.yaml")
    manifest = Path(args.manifest) if args.manifest else project.data_root / "manifests/images_manifest.csv"
    images_root = Path(args.images_root) if args.images_root else project.data_root / "images"
    registry = Path(args.registry) if args.registry else project.data_root / "manifests/dataset_registry.yaml"
    out_dir = Path(args.out_dir) if args.out_dir else project.path("paths.outputs") / "00_audit"

    for p, label in [(manifest, "图像清单"), (images_root, "图像目录")]:
        if not p.exists():
            print(f"[FATAL] {label}不存在: {p}", file=sys.stderr)
            return 2
    if not registry.is_file():
        print(f"[WARN] 数据集注册表不存在，跳过指纹比对: {registry}")
        registry = None

    print("=" * 78)
    print("数据集完整性检查（只读）")
    print("=" * 78)
    print(f"清单      : {manifest}")
    print(f"图像目录  : {images_root}")
    print(f"注册表    : {registry}")
    if args.no_hash:
        print("摘要复核  : 关闭（已跳过 SHA256/MD5，不检查重复图）")
    elif args.no_sha256:
        print("摘要复核  : 仅 MD5 查重（跳过 SHA256 比对）")
    else:
        print("摘要复核  : SHA256 + MD5 全量")

    rows, summary = run_audit(
        project_root=PROJECT_ROOT,
        manifest_path=manifest,
        images_root=images_root,
        dataset_cfg=load_config(args.dataset_config),
        registry_path=registry,
        out_csv=out_dir / "dataset_audit.csv",
        out_json=out_dir / "dataset_audit.json",
        verify_sha256=not (args.no_sha256 or args.no_hash),
        compute_digest=not args.no_hash,
    )

    print("\n逐视频统计:")
    for video, info in summary["videos"].items():
        print(f"  {video:<6} split={info['split']:<5} 清单 {info['manifest']:>4} / 磁盘 {info['disk']:>4}")
    print(f"\n总记录    : {summary['total_records']}")
    print(f"split分布 : {summary['split_counts']}")
    print(f"nlink分布 : {summary['nlink_distribution']}")
    print(f"指纹(重算): {summary['fingerprint_recomputed']}")
    print(f"指纹(登记): {summary['fingerprint_registry']}")
    print(f"指纹一致  : {summary['fingerprint_match']}")
    print(f"重复图组  : {summary['n_duplicate_groups']}")
    print(f"问题数    : {summary['n_problems']}")
    for p in summary["problems"][:20]:
        print("  -", p)
    print(f"告警数    : {summary['n_warnings']}")
    print(f"\n逐图审计: {out_dir / 'dataset_audit.csv'}")
    print(f"汇总    : {out_dir / 'dataset_audit.json'}")
    return 0 if summary["n_problems"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
