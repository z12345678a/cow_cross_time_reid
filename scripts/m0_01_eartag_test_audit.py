#!/usr/bin/env python3
"""
【迁移期脚本】M0-1 耳标检测器独立测试集复测

状态
  - 不属于 scripts/01–07 数据/标注流水线，保留为 M0 里程碑的评测入口。
  - 权重来自本项目 models/（经 config.py 相对解析）；
  - ear_tag_v1 数据集仍位于外部，由 .env 的 COW_EARTAG_DATASET_ROOT 提供，
    是本项目唯一可选的遗留评测依赖。

作用
  - 校验权重 SHA256，确保评测对象与记录一致
  - 在 ear_tag_v1 / test split（11_2 + 11_3）上执行 ultralytics val
  - 落盘指标、曲线、逐图预测、环境快照与完整运行参数

不训练、不修改任何权重。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from cow_reid.config import load_config  # noqa: E402

DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "detect_eartag.yaml"


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def resolve(path_str: str) -> Path:
    p = Path(path_str)
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def env_snapshot(device: int) -> dict:
    import torch
    import torchvision
    import ultralytics
    import cv2
    import numpy as np

    snap = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "hostname": platform.node(),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "python_executable": sys.executable,
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "ultralytics": ultralytics.__version__,
        "opencv": cv2.__version__,
        "numpy": np.__version__,
        "cuda_available": torch.cuda.is_available(),
        "torch_cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "device_index": device,
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(device)
        snap.update(
            {
                "device_name": props.name,
                "device_total_mem_gb": round(props.total_memory / 1024**3, 2),
                "device_capability": f"{props.major}.{props.minor}",
            }
        )
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,memory.used,memory.free,utilization.gpu",
             "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10,
        )
        snap["nvidia_smi"] = [ln.strip() for ln in out.stdout.strip().splitlines()]
    except Exception as exc:  # 仅记录，不影响评测
        snap["nvidia_smi"] = f"unavailable: {exc}"
    return snap


def to_jsonable(obj):
    """ultralytics 指标里含 numpy / tensor，递归转成可序列化对象。"""
    import numpy as np

    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, Path):
        return str(obj)
    return obj


def main() -> int:
    ap = argparse.ArgumentParser(description="M0-1 耳标检测器 test split 复测")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--device", type=int, default=None, help="覆盖配置中的 GPU 编号")
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--imgsz", type=int, default=None)
    ap.add_argument("--split", default=None)
    ap.add_argument("--name", default=None, help="输出子目录名")
    args = ap.parse_args()

    cfg = load_config(resolve(args.config))

    weights = cfg.path("weights")
    data_yaml = cfg.path("data")
    device = args.device if args.device is not None else int(cfg.get("device", 1))
    batch = args.batch if args.batch is not None else int(cfg.get("batch", 4))
    imgsz = args.imgsz if args.imgsz is not None else int(cfg.get("imgsz", 1920))
    split = args.split or cfg.get("split", "test")
    conf = float(cfg.get("conf", 0.001))
    iou = float(cfg.get("iou", 0.7))
    workers = int(cfg.get("workers", 8))

    for p, label in [(weights, "权重"), (data_yaml, "数据集配置")]:
        if not p.exists():
            print(f"[FATAL] {label}不存在: {p}", file=sys.stderr)
            return 2

    print("=" * 78)
    print("M0-1 耳标检测器独立测试集复测")
    print("=" * 78)

    actual_sha = sha256_file(weights)
    expected_sha = cfg.get("weights_sha256", "")
    print(f"权重路径: {weights}")
    print(f"权重 SHA256: {actual_sha}")
    if expected_sha:
        print(f"配置 SHA256: {expected_sha}")
        if actual_sha != expected_sha:
            print("[FATAL] 权重指纹与配置不一致，评测对象可能已被替换，终止。", file=sys.stderr)
            return 3
        print("SHA256 校验: 通过")
    else:
        print("[WARN] 配置未提供 weights_sha256，跳过一致性校验")

    snapshot = env_snapshot(device)
    print(f"GPU: {snapshot.get('device_name')} (index={device}) "
          f"PyTorch {snapshot['torch']} / ultralytics {snapshot['ultralytics']}")

    run_name = args.name or f"m0-1_eartag_test_{time.strftime('%Y%m%d_%H%M%S')}"
    out_root = PROJECT_ROOT / "outputs" / "00_audit"
    out_root.mkdir(parents=True, exist_ok=True)

    run_meta = {
        "stage": "M0-1",
        "task": "ear tag detector evaluation on independent test split",
        "run_name": run_name,
        "config_file": str(cfg.source_file),
        "config": cfg.raw,
        "resolved": {
            "weights": str(weights),
            "weights_sha256": actual_sha,
            "data": str(data_yaml),
            "split": split,
            "imgsz": imgsz,
            "batch": batch,
            "conf": conf,
            "iou": iou,
            "device": device,
            "workers": workers,
        },
        "command": " ".join([sys.executable, *sys.argv]),
        "environment": snapshot,
    }

    from ultralytics import YOLO

    model = YOLO(str(weights))
    t0 = time.time()
    metrics = model.val(
        data=str(data_yaml),
        split=split,
        imgsz=imgsz,
        batch=batch,
        conf=conf,
        iou=iou,
        device=device,
        workers=workers,
        project=str(out_root),
        name=run_name,
        plots=True,
        save_json=True,
        verbose=True,
    )
    elapsed = time.time() - t0

    save_dir = Path(metrics.save_dir)
    box = metrics.box
    summary = {
        "run_name": run_name,
        "split": split,
        "num_images": int(metrics.seen) if hasattr(metrics, "seen") else None,
        "num_instances": int(sum(getattr(metrics, "nt_per_class", [0]))),
        "precision_best_f1": float(box.mp),
        "recall_best_f1": float(box.mr),
        "mAP50": float(box.map50),
        "mAP50_95": float(box.map),
        "ap_per_class_50_95": [float(x) for x in box.maps],
        "results_dict": to_jsonable(getattr(metrics, "results_dict", {})),
        "speed_ms_per_image": to_jsonable(getattr(metrics, "speed", {})),
        "eval_seconds": round(elapsed, 2),
        "save_dir": str(save_dir),
    }

    (save_dir / "metrics_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    run_meta["result_summary"] = summary
    run_meta["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    (save_dir / "run_meta.json").write_text(
        json.dumps(run_meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # 单类别（ear_tag）逐类 AP
    names = getattr(model, "names", {0: "ear_tag"})
    lines = ["class_id,class_name,AP50_95"]
    for i, ap in enumerate(summary["ap_per_class_50_95"]):
        lines.append(f"{i},{names.get(i, i)},{ap:.6f}")
    (save_dir / "per_class_ap.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print()
    print("-" * 78)
    print(f"P (best F1) : {summary['precision_best_f1']:.4f}")
    print(f"R (best F1) : {summary['recall_best_f1']:.4f}")
    print(f"mAP50       : {summary['mAP50']:.4f}")
    print(f"mAP50-95    : {summary['mAP50_95']:.4f}")
    print(f"耗时        : {elapsed:.1f} s")
    print(f"产物目录    : {save_dir}")
    print("-" * 78)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
