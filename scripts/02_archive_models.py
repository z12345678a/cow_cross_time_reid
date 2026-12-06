#!/usr/bin/env python3
"""P4：把历史权重复制归档到项目 models/，并生成 models/registry.yaml。

原则
  - 只复制，不移动、不修改源文件
  - 复制前后分别计算 SHA256，必须一致
  - 已存在且内容一致则跳过；内容不同则中止，绝不覆盖
  - 来源路径只作为溯源信息写入 registry，运行时不依赖旧项目
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import yaml  # noqa: E402

from cow_reid.config import load_config  # noqa: E402
from cow_reid.io.manifest import sha256_file  # noqa: E402

# 模型元信息：路径由命令行提供，避免代码中出现服务器绝对路径
SPECS = [
    {
        "key": "eartag",
        "name": "eartag_det_yolov8n",
        "task": "ear_tag_detection",
        "purpose": "耳标检测基线，用于身份登记（Ear ID 读取入口）",
        "status": "baseline",
        "dest": "detector/eartag_yolov8n.pt",
        "framework": "ultralytics 8.x / YOLOv8",
        "architecture": "YOLOv8n, nc=1 (ear_tag)",
        "license": {
            "framework": "AGPL-3.0",
            "weights": "not_verified",
            "verified": False,
            "note": "框架为 AGPL-3.0；自训练权重许可证未由来源项目声明",
        },
        "training": {
            "dataset": "ear_tag_v1",
            "dataset_size": {"train": 2778, "val": 682, "test": 1438},
            "args": {"model": "yolov8n.pt", "imgsz": 1920, "epochs": 80,
                     "patience": 15, "batch": 4},
            "verified": "not_verified",
            "note": "训练参数取自来源项目记录，未在本项目重新训练",
        },
        "metrics": [
            {"name": "mAP50", "value": 0.9246, "split": "test 11_2+11_3",
             "source": "experiments/EXP-0001 (M0-1 复测)", "verified": True},
            {"name": "mAP50-95", "value": 0.6492, "split": "test 11_2+11_3",
             "source": "experiments/EXP-0001 (M0-1 复测)", "verified": True},
            {"name": "precision", "value": 0.8550, "split": "test 11_2+11_3",
             "source": "experiments/EXP-0001 (M0-1 复测)", "verified": True},
            {"name": "recall", "value": 0.8451, "split": "test 11_2+11_3",
             "source": "experiments/EXP-0001 (M0-1 复测)", "verified": True},
        ],
        "usage": "可直接用于耳标检测；跨场景表现需持续抽检",
    },
    {
        "key": "cow",
        "name": "cow_det_yolov8s",
        "task": "cow_body_detection",
        "purpose": "奶牛身体检测候选模型（M0-2 待验证，尚未验收）",
        "status": "candidate",
        "dest": "detector/cow_yolov8s.pt",
        "framework": "ultralytics 8.x / YOLOv8",
        "architecture": "YOLOv8s, nc=1 (cow)",
        "license": {
            "framework": "AGPL-3.0",
            "weights": "not_verified",
            "verified": False,
            "note": "框架为 AGPL-3.0；自训练权重许可证未由来源项目声明",
        },
        "training": {
            "dataset": "cow_det（来源项目自建）",
            "dataset_size": {"train": 144, "val": 37},
            "args": {"model": "yolov8s_local.pt", "imgsz": 960, "epochs": 50, "batch": 8},
            "verified": "not_verified",
            "note": "指标来自来源项目训练日志，未在本项目复测",
        },
        "metrics": [
            {"name": "mAP50", "value": 0.948, "split": "来源项目 val",
             "source": "旧项目训练日志", "verified": False},
            {"name": "mAP50-95", "value": 0.533, "split": "来源项目 val",
             "source": "旧项目训练日志", "verified": False},
        ],
        "usage": "仅可作为候选；未通过 M0-2 本场景标注评估前不得视为满足验收指标",
    },
    {
        "key": "reid",
        "name": "reid_multiview_legacy",
        "task": "reid_feature_embedding",
        "purpose": "历史多视角 ReID 权重，仅作参考归档",
        "status": "legacy_reference",
        "dest": "reid/reid_multiview_legacy.pth",
        "framework": "PyTorch",
        "architecture": "ResNet18 + 投影头（历史多视角训练）",
        "license": {"framework": "BSD-3-Clause (torchvision)", "weights": "not_verified",
                    "verified": False, "note": "来源项目未声明权重许可证"},
        "training": {"dataset": "unknown", "args": "unknown", "verified": "not_verified",
                     "note": "训练数据与参数未在来源项目中留存可核验记录"},
        "metrics": [],
        "usage": "禁止用于当前单视角 ReID 实验，仅保留以便追溯历史结果",
    },
]


def inspect_checkpoint(path: Path) -> dict:
    """只读加载 torch checkpoint，记录顶层键，用于核实格式。"""
    try:
        import torch
        obj = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:  # noqa: BLE001
        return {"format": "unknown", "error": str(exc)[:200], "verified": False}
    if isinstance(obj, dict):
        keys = list(obj.keys())
        detail = {}
        for k in keys:
            v = obj[k]
            if isinstance(v, dict):
                detail[k] = f"state_dict({len(v)} tensors)"
            else:
                detail[k] = type(v).__name__
        return {"format": "dict", "keys": keys, "detail": detail, "verified": True}
    return {"format": type(obj).__name__, "verified": True}


def main() -> int:
    ap = argparse.ArgumentParser(description="归档模型权重并生成注册表")
    ap.add_argument("--eartag-src", required=True)
    ap.add_argument("--cow-src", required=True)
    ap.add_argument("--reid-src", required=True)
    ap.add_argument("--eartag-project", default="unknown")
    ap.add_argument("--cow-project", default="unknown")
    ap.add_argument("--reid-project", default="unknown")
    ap.add_argument("--inspect", action="store_true", help="只读检查 torch checkpoint 顶层结构")
    args = ap.parse_args()

    src_map = {"eartag": Path(args.eartag_src), "cow": Path(args.cow_src), "reid": Path(args.reid_src)}
    project_map = {"eartag": args.eartag_project, "cow": args.cow_project, "reid": args.reid_project}
    model_root = load_config("configs/core/project.yaml").model_root

    entries = []
    for spec in SPECS:
        src = src_map[spec["key"]].resolve()
        if not src.is_file():
            print(f"[ERROR] 源权重不存在: {src}", file=sys.stderr)
            return 2
        dst = model_root / spec["dest"]
        dst.parent.mkdir(parents=True, exist_ok=True)

        sha_before = sha256_file(src)
        size = src.stat().st_size
        action = "copied"
        if dst.exists():
            if dst.stat().st_size == size and sha256_file(dst) == sha_before:
                action = "reused"
            else:
                print(f"[ABORT] 目标已存在且内容不同，拒绝覆盖: {dst}", file=sys.stderr)
                return 3
        else:
            tmp = dst.with_name(dst.name + ".part")
            if tmp.exists():
                tmp.unlink()
            shutil.copy2(src, tmp)
            os.replace(tmp, dst)

        sha_after = sha256_file(dst)
        if sha_after != sha_before:
            print(f"[ABORT] 复制后 SHA256 不一致: {dst}", file=sys.stderr)
            return 4

        entry = {
            "name": spec["name"],
            "task": spec["task"],
            "purpose": spec["purpose"],
            "status": spec["status"],
            "path": spec["dest"],
            "sha256": sha_after,
            "size_bytes": size,
            "framework": spec["framework"],
            "architecture": spec["architecture"],
            "license": spec["license"],
            "training": spec["training"],
            "metrics": spec["metrics"],
            "usage": spec["usage"],
            "source": {
                "project": project_map[spec["key"]],
                "origin_path": str(src),
                "sha256_before_copy": sha_before,
                "sha256_after_copy": sha_after,
                "copy_action": action,
                "copied_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            },
            "acquisition": "由本项目从来源项目复制归档；需按本文件 SHA256 校验",
        }
        if args.inspect and dst.suffix == ".pth":
            entry["checkpoint_inspection"] = inspect_checkpoint(dst)

        entries.append(entry)
        print(f"[{action}] {spec['name']} -> {spec['dest']}  {size} B  sha={sha_after[:16]}…")

    registry = {
        "schema_version": 1,
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "generated_by": "scripts/02_archive_models.py",
        "generator_sha256": sha256_file(__file__),
        "path_base": "models/",
        "status_values": ["baseline", "candidate", "legacy_reference"],
        "models": entries,
    }
    out = model_root / "registry.yaml"
    with out.open("w", encoding="utf-8") as f:
        yaml.safe_dump(registry, f, allow_unicode=True, sort_keys=False)

    print(f"\n注册表: {out}")
    missing = [m["name"] for m in entries if not (model_root / m["path"]).is_file()]
    return 0 if not missing else 5


if __name__ == "__main__":
    raise SystemExit(main())
