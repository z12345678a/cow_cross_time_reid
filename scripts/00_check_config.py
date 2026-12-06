#!/usr/bin/env python3
"""配置自检：打印解析后的根目录、数据集与权重路径。

用法
    python scripts/00_check_config.py
    COW_VIDEO_ROOT=/path/to/videos python scripts/00_check_config.py --dataset
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from cow_reid.config import ConfigError, dataset_videos, load_config  # noqa: E402


def _print_project(cfg) -> None:
    print("[project]")
    print(f"  project_root : {cfg.project_root}")
    print(f"  data_root    : {cfg.data_root}  (exists={cfg.data_root.exists()})")
    print(f"  model_root   : {cfg.model_root}  (exists={cfg.model_root.exists()})")
    print(f"  video_root   : {cfg.video_root}")
    print(f"  device       : {cfg.get_int('runtime.device')}")
    print(f"  seed         : {cfg.get_int('project.seed')}")
    print(f"  outputs      : {cfg.path('paths.outputs')}")
    print(f"  experiments  : {cfg.path('paths.experiments')}")


def _print_dataset(cfg) -> None:
    print("[dataset]")
    print(f"  name         : {cfg.get('name')} {cfg.get('version')}")
    for split, names in cfg.get("splits").items():
        print(f"  {split:<13}: {', '.join(names)}")
    videos = dataset_videos(cfg)
    print(f"  videos       : {len(videos)}")
    missing = [v["name"] for v in videos if not v["path"].exists()]
    print(f"  missing files: {missing if missing else 'none'}")
    for v in videos[:2]:
        print(f"    {v['name']}: {v['path']}")


def _print_model(cfg, label: str) -> None:
    print(f"[model:{label}]")
    print(f"  task         : {cfg.get('task')}")
    print(f"  weights      : {cfg.path('weights')}  (exists={cfg.path('weights').exists()})")
    print(f"  sha256       : {cfg.get('sha256')}")
    print(f"  status       : {cfg.get('status')}")


def main() -> int:
    ap = argparse.ArgumentParser(description="配置与路径解析自检")
    ap.add_argument("--project", default="configs/core/project.yaml")
    ap.add_argument("--dataset", action="store_true", help="同时检查数据集配置")
    ap.add_argument("--model", default=None, help="同时检查模型配置，如 configs/models/cow_det.yaml")
    args = ap.parse_args()

    try:
        _print_project(load_config(args.project))
        if args.dataset:
            _print_dataset(load_config("configs/datasets/cows_2026.yaml"))
        if args.model:
            _print_model(load_config(args.model), args.model)
    except ConfigError as exc:
        print(f"[CONFIG ERROR] {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
