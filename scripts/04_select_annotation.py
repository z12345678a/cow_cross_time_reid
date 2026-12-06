#!/usr/bin/env python3
"""04 奶牛身体标注样本分层抽样（只读源图）。

流程
  1. 读取 data/manifests/images_manifest.csv 建立帧索引（不访问旧项目）；
  2. 用 configs/models/cow_det.yaml 登记的权重做场景预筛（可复用扫描结果）；
  3. 每视频按时间分箱 + 场景配额抽样，默认 50 张/视频；
  4. 在 --out-dir 下建立 images/ 硬链接（不复制原图）并写 sample_manifest.csv；
  5. 可选 --preview 生成缩略图、总览拼图与浏览面板。

不写入任何标注真值。--out-dir 已存在清单时默认拒绝覆盖，需显式 --force。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from cow_reid.config import load_config  # noqa: E402
from cow_reid.datasets import selection  # noqa: E402
from cow_reid.io.manifest import write_csv  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="奶牛身体标注样本分层抽样")
    ap.add_argument("--manifest", default=None, help="默认 <DATA_ROOT>/manifests/images_manifest.csv")
    ap.add_argument("--model-config", default="configs/models/cow_det.yaml")
    ap.add_argument("--dataset-config", default="configs/datasets/cows_2026.yaml")
    ap.add_argument("--scan-csv", default=None, help="默认 outputs/00_audit/cow_body_prescreen_scan_project.csv")
    ap.add_argument("--force-scan", action="store_true", help="忽略已有扫描结果，重新推理")
    ap.add_argument("--out-dir", required=True, help="标注样本输出目录（项目内）")
    ap.add_argument("--per-video", type=int, default=selection.PER_VIDEO_DEFAULT)
    ap.add_argument("--device", type=int, default=None)
    ap.add_argument("--imgsz", type=int, default=None)
    ap.add_argument("--conf", type=float, default=None)
    ap.add_argument("--iou", type=float, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--preview", action="store_true", help="生成缩略图/拼图/浏览面板")
    ap.add_argument("--force", action="store_true", help="允许覆盖已存在的样本清单")
    ap.add_argument("--dry-run", action="store_true", help="只检查配置与权重、统计帧数，不扫描不写盘")
    args = ap.parse_args()

    project = load_config("configs/core/project.yaml")
    manifest = Path(args.manifest) if args.manifest else project.data_root / "manifests/images_manifest.csv"
    if not manifest.is_file():
        print(f"[FATAL] 图像清单不存在: {manifest}", file=sys.stderr)
        return 2

    model_cfg = load_config(args.model_config)
    weights = model_cfg.path("weights")
    expected_sha = str(model_cfg.get("sha256"))
    device = args.device if args.device is not None else project.get_int("runtime.device")
    imgsz = args.imgsz or model_cfg.get_int("infer.imgsz", 1280)
    conf = args.conf if args.conf is not None else model_cfg.get_float("infer.conf", 0.25)
    iou = args.iou if args.iou is not None else model_cfg.get_float("infer.iou", 0.6)

    print("=" * 78)
    print("奶牛身体标注样本分层抽样")
    print("=" * 78)
    print(f"帧清单  : {manifest}")
    print(f"权重    : {weights}")
    if not weights.is_file():
        print("[FATAL] 权重不存在", file=sys.stderr)
        return 2
    if not selection.weights_sha256_ok(weights, expected_sha):
        print("[FATAL] 权重 SHA256 与模型配置不一致", file=sys.stderr)
        return 3
    print("权重校验: 通过")

    frame_rows = selection.load_frame_index(manifest, PROJECT_ROOT)
    videos = list(load_config(args.dataset_config).get("videos").keys())
    counts = {v: sum(1 for r in frame_rows if r["video"] == v) for v in videos}
    print(f"帧总数  : {len(frame_rows)}  {counts}")

    if args.dry_run:
        print("\n[dry-run] 配置、权重与帧索引检查通过；未执行扫描、未写盘。")
        return 0

    scan_csv = Path(args.scan_csv) if args.scan_csv else project.path("paths.outputs") / "00_audit/cow_body_prescreen_scan_project.csv"
    scan_rows = selection.scan_frames(
        frame_rows, weights, scan_csv,
        force=args.force_scan, device=device, imgsz=imgsz, conf=conf, iou=iou,
    )

    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = (PROJECT_ROOT / out_dir).resolve()
    if (out_dir / "sample_manifest.csv").is_file() and not args.force:
        print(f"[ABORT] 已存在样本清单，拒绝覆盖: {out_dir / 'sample_manifest.csv'}\n"
              f"        如确认重做，请加 --force 或换 --out-dir", file=sys.stderr)
        return 4

    picked, summary = selection.select_samples(
        scan_rows, videos, per_video=args.per_video, seed=args.seed,
    )
    rows = selection.build_manifest_rows(picked, PROJECT_ROOT, out_dir)

    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(out_dir / "sample_manifest.csv", rows)
    (out_dir / "selection_summary.json").write_text(
        json.dumps({"per_video": summary, "total": len(rows),
                    "quotas": selection.QUOTAS_DEFAULT, "seed": args.seed},
                   ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (out_dir / "classes.txt").write_text("cow\nignore\n", encoding="utf-8")
    print(f"\n总计: {len(rows)} 张 -> {out_dir / 'images'}")
    print(f"清单: {out_dir / 'sample_manifest.csv'}")

    if args.preview:
        panel = selection.build_preview(out_dir / "sample_manifest.csv", out_dir / "preview", PROJECT_ROOT)
        print(f"面板: {panel}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
