#!/usr/bin/env python3
"""P4：运行环境与模型资产自检。

只做检查：不加载模型权重做推理、不训练、不读视频。
退出码：0 全部通过；1 存在失败项。
"""
from __future__ import annotations

import platform
import sys
from importlib import metadata
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import yaml  # noqa: E402

from cow_reid.config import ConfigError, load_config  # noqa: E402
from cow_reid.io.manifest import sha256_file  # noqa: E402

REQUIRED_PACKAGES = ["torch", "torchvision", "ultralytics", "opencv-python", "numpy", "PyYAML"]
REQUIRED_DIRS = [
    "data/images", "data/manifests", "data/manifests/checksums",
    "data/annotations/cow_body/v1/images", "data/annotations/cow_body/v1/labels",
    "models/detector", "models/reid",
    "configs/core", "configs/datasets", "configs/models",
    "src/cow_reid", "scripts", "tests",
]
OPTIONAL_DIRS = ["outputs", "logs", "experiments", "reports", "docs"]
CONFIG_PAIRS = [  # (运行时配置, registry 中的模型名)
    ("configs/models/eartag_det.yaml", "eartag_det_yolov8n"),
    ("configs/models/cow_det.yaml", "cow_det_yolov8s"),
]

_results: list[tuple[str, str, str]] = []


def record(level: str, item: str, detail: str) -> None:
    _results.append((level, item, detail))


def check_python_env() -> dict:
    info = {"python": platform.python_version(), "platform": platform.platform()}
    for pkg in REQUIRED_PACKAGES:
        try:
            info[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            info[pkg] = "not_installed"
            record("FAIL", f"依赖 {pkg}", "未安装")
    if info["python"].split(".")[:2] < ["3", "10"]:
        record("FAIL", "Python 版本", f"{info['python']} < 3.10")
    else:
        record("OK", "Python", info["python"])

    # OpenCV 多包共存检查
    dists = [d.metadata["Name"] for d in metadata.distributions()
             if (d.metadata["Name"] or "").lower().startswith("opencv")]
    if len(dists) > 2:
        record("WARN", "OpenCV 包", f"检测到多个发行版: {sorted(set(dists))}")
    try:
        import cv2
        info["cv2_runtime"] = cv2.__version__
        record("OK", "OpenCV 实际加载", cv2.__version__)
    except Exception as exc:  # noqa: BLE001
        record("FAIL", "OpenCV 导入", str(exc)[:120])
    return info


def check_gpu() -> list[dict]:
    import warnings

    try:
        import torch
    except Exception as exc:  # noqa: BLE001
        record("FAIL", "PyTorch 导入", str(exc)[:120])
        return []
    with warnings.catch_warnings():
        # 架构不兼容会在此处刷屏，改由下方显式检查并汇报
        warnings.filterwarnings("ignore", message=".*not compatible with the current PyTorch installation.*")
        if not torch.cuda.is_available():
            record("WARN", "CUDA", "不可用，只能 CPU 运行")
            return []
        arch_list = set(torch.cuda.get_arch_list())
        compiled = []
        for a in arch_list:
            if a.startswith("sm_"):
                digits = a[3:]
                compiled.append((int(digits[:-1]), int(digits[-1])))
        gpus = []
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            free, total = torch.cuda.mem_get_info(i)
            arch = f"sm_{props.major}{props.minor}"
            # 主版本相同且编译的次版本不高于设备时可运行（次版本向后兼容）
            supported = any(mj == props.major and mn <= props.minor for mj, mn in compiled)
            gpus.append({
                "index": i, "name": props.name, "capability": f"{props.major}.{props.minor}",
                "arch": arch, "arch_supported": supported,
                "total_gib": round(total / 1024 ** 3, 1), "free_gib": round(free / 1024 ** 3, 1),
            })
            if not supported:
                record("WARN", f"GPU{i} 架构", f"{arch} 不被 torch {torch.__version__} 支持，暂不可用")
    record("OK", "CUDA", f"{torch.version.cuda}，{len(gpus)} 块 GPU")
    return gpus


def load_registry() -> dict:
    path = PROJECT_ROOT / "models/registry.yaml"
    if not path.is_file():
        record("FAIL", "模型注册表", f"缺失: {path.relative_to(PROJECT_ROOT)}")
        return {}
    record("OK", "模型注册表", str(path.relative_to(PROJECT_ROOT)))
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def check_models(registry: dict) -> None:
    models = registry.get("models", [])
    if not models:
        record("FAIL", "权重登记", "注册表中没有模型")
        return
    for m in models:
        p = PROJECT_ROOT / "models" / m["path"]
        if not p.is_file():
            record("FAIL", m["name"], f"文件缺失: {p.relative_to(PROJECT_ROOT)}")
            continue
        if p.stat().st_size != m["size_bytes"]:
            record("FAIL", m["name"], "文件大小与注册表不一致")
            continue
        digest = sha256_file(p)
        if digest != m["sha256"]:
            record("FAIL", m["name"], f"SHA256 不一致: {digest[:16]}…")
        else:
            record("OK", m["name"], f"{m['status']}  {digest[:16]}…")


def check_configs(registry: dict) -> None:
    by_name = {m["name"]: m for m in registry.get("models", [])}
    try:
        load_config("configs/core/project.yaml")
        record("OK", "配置加载", "configs/core/project.yaml")
        load_config("configs/datasets/cows_2026.yaml")
        record("OK", "配置加载", "configs/datasets/cows_2026.yaml")
    except ConfigError as exc:
        record("FAIL", "配置加载", str(exc)[:160])
        return

    for cfg_path, reg_name in CONFIG_PAIRS:
        try:
            cfg = load_config(cfg_path)
        except ConfigError as exc:
            record("FAIL", cfg_path, str(exc)[:160])
            continue
        rec = by_name.get(reg_name)
        if rec is None:
            record("FAIL", cfg_path, f"注册表中缺少 {reg_name}")
        elif cfg.get("sha256") != rec["sha256"]:
            record("FAIL", cfg_path, "配置与注册表 SHA256 不一致")
        else:
            record("OK", cfg_path, "与注册表一致")


def check_dirs() -> None:
    for rel in REQUIRED_DIRS:
        if (PROJECT_ROOT / rel).is_dir():
            record("OK", f"目录 {rel}", "存在")
        else:
            record("FAIL", f"目录 {rel}", "缺失")
    for rel in OPTIONAL_DIRS:
        if not (PROJECT_ROOT / rel).is_dir():
            record("WARN", f"目录 {rel}", "缺失（按需创建）")


def main() -> int:
    print("=" * 60)
    print("CowCrossTime-ReID 环境自检")
    print("=" * 60)
    env = check_python_env()
    gpus = check_gpu()
    registry = load_registry()
    if registry:
        check_models(registry)
    check_configs(registry)
    check_dirs()

    print(f"\nPython {env['python']}  {env['platform']}")
    for k in REQUIRED_PACKAGES:
        print(f"  {k:<14}{env.get(k)}")
    if gpus:
        for g in gpus:
            flag = "" if g["arch_supported"] else "  [架构不支持]"
            print(f"  GPU{g['index']}  {g['name']}  cc{g['capability']}  "
                  f"{g['free_gib']}/{g['total_gib']} GiB 空闲{flag}")

    print("\n检查明细:")
    for level, item, detail in _results:
        print(f"  [{level:<4}] {item:<28} {detail}")

    fails = sum(1 for lv, _, _ in _results if lv == "FAIL")
    warns = sum(1 for lv, _, _ in _results if lv == "WARN")
    print(f"\n结果: {len(_results)} 项  通过 {len(_results) - fails - warns}  警告 {warns}  失败 {fails}")
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
