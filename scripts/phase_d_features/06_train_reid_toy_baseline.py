#!/usr/bin/env python3
"""CowCrossTime-ReID Toy Baseline：冻结 ResNet50 特征 + 8 类最近类中心分类。

只读正式图库；全部实验结果写入 outputs/toy_baseline/<run_id>/。
不训练网络，不修改图片、Mask、身份表或审核记录。
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as T
from torchvision.models import ResNet50_Weights, resnet50
from sklearn.metrics import silhouette_score

sys.path.insert(0, str(Path(__file__).resolve().parent))

import importlib.util as _ilu  # noqa: E402

_GUARD_SPEC = _ilu.spec_from_file_location(
    "run_guard_v2", Path(__file__).resolve().parent / "04_run_guard_v2.py"
)
run_guard = _ilu.module_from_spec(_GUARD_SPEC)  # type: ignore[arg-type]
_GUARD_SPEC.loader.exec_module(run_guard)  # type: ignore[union-attr]

PROJECT = Path("/data1/cow_multiview_new/cow_cross_time_reid")
REPORTS = PROJECT / "reports"
INVENTORY = REPORTS / "toy_baseline_sample_inventory.csv"
SPLIT_PLAN = REPORTS / "toy_baseline_split_plan.csv"
MANIFEST = PROJECT / "data/gallery/gallery_manifest.csv"
IDENTITY_OBS = PROJECT / "data/identity/identity_observations.csv"
OUT_ROOT = PROJECT / "outputs/toy_baseline"
REPORT_PATH = REPORTS / "TOY_BASELINE_REPORT.md"

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
EXCLUDED = {"2025-09-26_0699"}


class DataValidationError(RuntimeError):
    pass


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def sha256_file(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def validate(rows: list[dict], plan: list[dict], manifest: dict[str, dict]) -> dict:
    errors: list[str] = []
    if len(rows) != 25:
        errors.append(f"实验样本应为 25 张，实际 {len(rows)}")
    obs = {r["observation_id"] for r in rows}
    if obs & EXCLUDED:
        errors.append("0699 不应进入实验")
    if len(obs) != 8:
        errors.append(f"身份数应为 8，实际 {len(obs)}")
    if any(r["grade"] != "A" for r in rows):
        errors.append("存在非 A 级图片")
    if len({r["image_id"] for r in rows}) != len(rows):
        errors.append("image_id 重复")

    split_counts = Counter(r["proposed_split"] for r in rows)
    if split_counts != Counter({"train": 16, "test": 9}):
        errors.append(f"划分数量不符：{dict(split_counts)}")
    train_obs = {r["observation_id"] for r in rows if r["proposed_split"] == "train"}
    test_obs = {r["observation_id"] for r in rows if r["proposed_split"] == "test"}
    if train_obs != obs or test_obs != obs:
        errors.append("并非 8 个身份都同时出现在训练集和测试集")

    track_splits = defaultdict(set)
    for r in rows:
        track_splits[(r["date"], r["track_id"])].add(r["proposed_split"])
    leaked = {k: v for k, v in track_splits.items() if len(v) > 1}
    if leaked:
        errors.append(f"Track 跨集合：{leaked}")

    plan_map = {p["observation_id"]: p for p in plan}
    for oid in obs:
        p = plan_map.get(oid)
        if not p:
            errors.append(f"{oid} 缺少划分方案")
            continue
        for split, key in (("train", "train_tracks"), ("test", "test_tracks")):
            expected = {t for t in p[key].split("|") if t and t != "-"}
            actual = {r["track_id"] for r in rows if r["observation_id"] == oid and r["proposed_split"] == split}
            if expected != actual:
                errors.append(f"{oid} {split} track 与方案不一致：{expected} != {actual}")

    for r in rows:
        m = manifest.get(r["image_id"])
        if not m:
            errors.append(f"{r['image_id']} 不在 gallery_manifest")
            continue
        for field in ("observation_id", "ear_id", "track_id", "frame_id"):
            if str(m[field]) != str(r[field]):
                errors.append(f"{r['image_id']} manifest {field} 不一致")
        if m["visual_grade"] != "A":
            errors.append(f"{r['image_id']} manifest 非 A 级")
        for key in ("crop_path", "mask_path"):
            pth = Path(m[key])
            if not pth.is_file():
                errors.append(f"{r['image_id']} 缺少 {key}: {pth}")
        img = cv2.imread(m["crop_path"])
        msk = cv2.imread(m["mask_path"], cv2.IMREAD_GRAYSCALE)
        if img is None:
            errors.append(f"{r['image_id']} 图片不可读")
            continue
        if msk is None:
            errors.append(f"{r['image_id']} Mask 不可读")
            continue
        if img.shape[:2] != msk.shape[:2]:
            errors.append(f"{r['image_id']} 图片与 Mask 尺寸不一致")
        uniq = np.unique(msk)
        if not set(uniq.tolist()) <= {0, 255, 1}:
            errors.append(f"{r['image_id']} Mask 不是二值图：{uniq[:8]}")
        ratio = float((msk > 127).mean())
        if not 0.05 <= ratio <= 0.95:
            errors.append(f"{r['image_id']} Mask 前景比例异常：{ratio:.3f}")

    if errors:
        raise DataValidationError("；".join(errors))

    return {
        "rows": len(rows), "identities": len(obs), "train": split_counts["train"],
        "test": split_counts["test"], "tracks": len(track_splits),
        "excluded": sorted(EXCLUDED),
        "identities_list": sorted(obs),
    }


class MaskedCropTransform:
    def __init__(self, size: int = 224):
        self.size = size
        self.normalize = T.Compose([T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])

    def __call__(self, image_bgr: np.ndarray, mask: np.ndarray) -> torch.Tensor:
        m = (mask > 127).astype(np.uint8)
        ys, xs = np.nonzero(m)
        h, w = m.shape
        pad = int(0.04 * max(xs.max() - xs.min() + 1, ys.max() - ys.min() + 1))
        x0, x1 = max(0, xs.min() - pad), min(w, xs.max() + 1 + pad)
        y0, y1 = max(0, ys.min() - pad), min(h, ys.max() + 1 + pad)
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        rgb = rgb * m[..., None]
        crop = rgb[y0:y1, x0:x1]
        crop = cv2.resize(crop, (self.size, self.size), interpolation=cv2.INTER_AREA)
        return self.normalize(crop)


def build_backbone(device: torch.device):
    model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)
    model.fc = nn.Identity()
    model.eval().to(device)
    return model


def extract_features(rows: list[dict], manifest: dict[str, dict], device: torch.device, batch_size: int = 8):
    transform = MaskedCropTransform()
    model = build_backbone(device)
    feats = []
    for start in range(0, len(rows), batch_size):
        batch_rows = rows[start:start + batch_size]
        tensors = []
        for r in batch_rows:
            m = manifest[r["image_id"]]
            img = cv2.imread(m["crop_path"])
            msk = cv2.imread(m["mask_path"], cv2.IMREAD_GRAYSCALE)
            tensors.append(transform(img, msk))
        x = torch.stack(tensors).to(device)
        with torch.no_grad():
            f = model(x)
            f = torch.nn.functional.normalize(f, dim=1)
        feats.append(f.cpu().numpy())
    return np.concatenate(feats, axis=0).astype(np.float32)


def centroid_classify(train_f, train_y, test_f, classes):
    centroids = np.stack([train_f[train_y == c].mean(axis=0) for c in classes])
    centroids /= np.linalg.norm(centroids, axis=1, keepdims=True) + 1e-12
    scores = test_f @ centroids.T
    return classes[scores.argmax(axis=1)], scores, centroids


def main() -> None:
    parser = argparse.ArgumentParser(description="CowCrossTime-ReID Toy Baseline（冻结 ResNet50 特征）")
    parser.add_argument("--device", default="auto", help="auto / cpu / cuda:0 / cuda:1")
    parser.add_argument("--backbone", default="resnet50", choices=["resnet50"], help="目前仅支持 resnet50")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    inventory = read_csv(INVENTORY)
    plan = read_csv(SPLIT_PLAN)
    manifest_rows = read_csv(MANIFEST)
    manifest = {r["image_id"]: r for r in manifest_rows}
    rows = [r for r in inventory if r["proposed_split"] in {"train", "test"}]

    run = run_guard.Run(
        script_name="06_train_reid_toy_baseline.py",
        script_path=Path(__file__),
        run_root=OUT_ROOT,
        profile="temp",
        official_outputs=[],
    )
    out = run.run_dir
    try:
        run.collect_inputs(
            [(INVENTORY, "sample_inventory"), (SPLIT_PLAN, "split_plan"),
             (MANIFEST, "gallery_manifest"), (IDENTITY_OBS, "identity_observations")]
            + [(Path(manifest[r["image_id"]]["crop_path"]), f"crop_{r['image_id']}") for r in rows]
            + [(Path(manifest[r["image_id"]]["mask_path"]), f"mask_{r['image_id']}") for r in rows]
        )

        validation = validate(rows, plan, manifest)
        (out / "validation.json").write_text(json.dumps(validation, ensure_ascii=False, indent=2), encoding="utf-8")

        if args.device == "auto":
            device = torch.device("cuda:1" if torch.cuda.is_available() and torch.cuda.device_count() > 1 else ("cuda:0" if torch.cuda.is_available() else "cpu"))
        else:
            device = torch.device(args.device)
        if device.type == "cuda" and device.index == 2:
            raise RuntimeError("device 2 是 Blackwell，当前 PyTorch 不支持 sm_120；请使用 cuda:0 / cuda:1 / cpu")

        features = extract_features(rows, manifest, device)
        ids = np.array([r["image_id"] for r in rows])
        obs = np.array([r["observation_id"] for r in rows])
        tracks = np.array([r["track_id"] for r in rows])
        splits = np.array([r["proposed_split"] for r in rows])
        labels = np.array([r["observation_id"] for r in rows])

        train_mask = splits == "train"
        test_mask = splits == "test"
        classes = np.array(sorted(set(labels[train_mask])))
        train_f, train_y = features[train_mask], labels[train_mask]
        test_f, test_y = features[test_mask], labels[test_mask]

        pred, scores, centroids = centroid_classify(train_f, train_y, test_f, classes)
        train_pred, train_scores, _ = centroid_classify(train_f, train_y, train_f, classes)
        nn_sim = test_f @ train_f.T
        nn_idx = nn_sim.argmax(axis=1)
        nn_pred = train_y[nn_idx]
        nn_score = nn_sim.max(axis=1)

        class_to_idx = {c: i for i, c in enumerate(classes)}
        conf = np.zeros((len(classes), len(classes)), dtype=int)
        for t, p in zip(test_y, pred):
            conf[class_to_idx[t], class_to_idx[p]] += 1
        acc = float((pred == test_y).mean())
        recalls = []
        for c in classes:
            i = class_to_idx[c]
            support = int(conf[i].sum())
            recalls.append(conf[i, i] / support if support else 0.0)
        balanced = float(np.mean(recalls))

        pred_rows, error_rows = [], []
        for i, r in enumerate([x for x, m in zip(rows, test_mask) if m]):
            true, p = test_y[i], pred[i]
            score = float(scores[i, class_to_idx[p]])
            true_score = float(scores[i, class_to_idx[true]])
            sorted_scores = np.sort(scores[i])[::-1]
            margin = float(sorted_scores[0] - sorted_scores[1]) if len(sorted_scores) > 1 else 0.0
            rec = {
                "image_id": r["image_id"], "observation_id": r["observation_id"],
                "ear_id": r["ear_id"], "track_id": r["track_id"], "split": "test",
                "true_label": true, "predicted_label": p, "correct": int(true == p),
                "pred_score": round(score, 4), "true_score": round(true_score, 4),
                "margin": round(margin, 4), "nn_predicted": str(nn_pred[i]),
                "nn_score": round(float(nn_score[i]), 4),
            }
            pred_rows.append(rec)
            if true != p:
                error_rows.append(rec)

        per_class = []
        for c in classes:
            i = class_to_idx[c]
            support = int(conf[i].sum())
            per_class.append({
                "observation_id": str(c), "train_images": int((train_y == c).sum()),
                "test_images": support, "correct": int(conf[i, i]),
                "recall": round(conf[i, i] / support, 4) if support else 0.0,
                "mean_pred_score": round(float(scores[test_y == c].max(axis=1).mean()), 4) if support else 0.0,
            })

        try:
            sil = float(silhouette_score(features, labels))
        except Exception:
            sil = None

        metrics = {
            "scope": "toy_baseline_8class",
            "classes": classes.tolist(),
            "n_train": int(train_mask.sum()), "n_test": int(test_mask.sum()),
            "accuracy": round(acc, 4), "balanced_accuracy": round(balanced, 4),
            "train_centroid_accuracy": round(float((train_pred == train_y).mean()), 4),
            "nn_1_test_accuracy": round(float((nn_pred == test_y).mean()), 4),
            "silhouette_all_25": None if sil is None else round(sil, 4),
            "feature_dim": int(features.shape[1]),
            "backbone": "resnet50_imagenet1k_v1_frozen",
            "classifier": "nearest_class_centroid_cosine",
            "device": str(device),
            "caveat": "测试集每类仅 1-2 张，指标无统计意义，只用于流程验证。",
        }

        write_csv(out / "predictions.csv", pred_rows, list(pred_rows[0].keys()))
        write_csv(out / "errors.csv", error_rows, list(pred_rows[0].keys()))
        write_csv(out / "per_identity_metrics.csv", per_class, list(per_class[0].keys()))
        write_csv(out / "confusion_matrix.csv",
                  [{"true_label": classes[i], **{classes[j]: int(conf[i, j]) for j in range(len(classes))}}
                   for i in range(len(classes))],
                  ["true_label"] + classes.tolist())
        np.savez_compressed(out / "features.npz", features=features, image_id=ids, observation_id=obs,
                            track_id=tracks, split=splits, label=labels)
        (out / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

        # 混淆矩阵图
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(9, 8))
        im = ax.imshow(conf, cmap="Blues")
        ax.set_xticks(range(len(classes))); ax.set_yticks(range(len(classes)))
        ax.set_xticklabels(classes, rotation=45, ha="right", fontsize=8)
        ax.set_yticklabels(classes, fontsize=8)
        ax.set_xlabel("Predicted"); ax.set_ylabel("True")
        for i in range(len(classes)):
            for j in range(len(classes)):
                ax.text(j, i, conf[i, j], ha="center", va="center",
                        color="white" if conf[i, j] > conf.max() / 2 else "black")
        fig.colorbar(im, ax=ax)
        fig.tight_layout()
        fig.savefig(out / "confusion_matrix.png", dpi=150)
        plt.close(fig)

        run.record_outputs([out / n for n in ["validation.json", "predictions.csv", "errors.csv",
                                             "per_identity_metrics.csv", "confusion_matrix.csv",
                                             "features.npz", "metrics.json", "confusion_matrix.png"]])
        run.finish("success", extra={"metrics": metrics})
        run.print_summary()

        # 报告
        lines = [
            "# CowCrossTime-ReID Toy Baseline 报告",
            "",
            f"> 运行时间：{datetime.now().astimezone().isoformat(timespec='seconds')}",
            f"> 运行目录：`{out}`",
            "> 性质：流程验证（Toy Baseline），不是正式 ReID 实验",
            "",
            "## 一、实验范围与数据校验",
            "",
            f"- 使用 8 个身份、25 张 A 级图；排除 `2025-09-26_0699` 与全部 B 级图。",
            f"- 训练 {validation['train']} 张 / 测试 {validation['test']} 张，共 {validation['tracks']} 条 Track。",
            "- 固定使用 `toy_baseline_split_plan.csv` 的 Track 划分，未重新随机划分。",
            "- 校验通过：图片/Mask 可读且尺寸一致、Mask 为二值且前景比例正常、身份与 Track 信息与 manifest 一致、无 Track 跨集合。",
            "",
            "## 二、方法",
            "",
            "- 特征：`ResNet50 ImageNet1K V1` 冻结权重，去掉分类层，输出 2048 维并 L2 归一化。",
            "- 预处理：按 Mask 外接框裁剪，Mask 外背景置黑，缩放到 224×224，ImageNet 归一化。",
            "- 分类：训练集每类特征均值作为类中心，测试图按余弦相似度取最近类中心；另附 1-NN 作为一致性检查。",
            "- 未训练任何 ReID 网络，未使用 B 级 Mask，未合并跨日期 UNKNOWN 身份。",
            "",
            "## 三、流程验证结果",
            "",
            f"- 测试样本：{metrics['n_test']} 张（每类 1–2 张）。",
            f"- 最近类中心准确率：**{acc:.3f}**（{int((pred == test_y).sum())}/{metrics['n_test']}）。",
            f"- 平衡准确率：{balanced:.3f}。",
            f"- 1-NN 参考准确率：{metrics['nn_1_test_accuracy']:.3f}。",
            f"- 训练集类中心拟合准确率：{metrics['train_centroid_accuracy']:.3f}（仅检查流程，不是泛化指标）。",
            f"- 全体 25 张特征的 silhouette：{metrics['silhouette_all_25']}（描述性指标，样本太少）。",
            "",
            "### 各身份结果",
            "",
            "| 身份 | 训练图 | 测试图 | 正确 | Recall | 平均预测相似度 |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for r in per_class:
            lines.append(f"| {r['observation_id']} | {r['train_images']} | {r['test_images']} | {r['correct']} | {r['recall']:.2f} | {r['mean_pred_score']:.3f} |")

        lines += [
            "",
            "### 混淆矩阵（行=真实，列=预测）",
            "",
            "| 真实 \\ 预测 | " + " | ".join(classes) + " |",
            "|---|" + "---:|" * len(classes),
        ]
        for i, c in enumerate(classes):
            lines.append(f"| {c} | " + " | ".join(str(int(x)) for x in conf[i]) + " |")

        lines += [
            "",
            "### 错误样本",
            "",
        ]
        if error_rows:
            lines += ["| image_id | 真实 | 预测 | 预测相似度 | 1-NN 预测 |", "|---|---|---|---:|---|"]
            for r in error_rows:
                lines.append(f"| {r['image_id']} | {r['true_label']} | {r['predicted_label']} | {r['pred_score']:.3f} | {r['nn_predicted']} |")
        else:
            lines.append("- 无")

        lines += [
            "",
            "## 四、结论",
            "",
            "### 流程验证结论",
            "",
            "- 数据加载、Mask 处理、冻结特征提取、8 类训练/测试划分、预测、混淆矩阵和错误清单均能完整跑通。",
            "- Track 隔离生效：同一 Track 的图片没有跨训练/测试集合。",
            "- 本结果可以用于确认后续 ReID 代码接口和数据管线，不可用于比较模型或报告识别性能。",
            "",
            "### 性能结论",
            "",
            "- **不能得出模型性能结论。** 测试集只有 9 张，除 0331 外每类仅 1 张；单张错误或正确都会让准确率大幅波动。",
            "- 当前 8 个身份、25 张 A 级图远低于稳定评估所需规模；本轮数字仅作流程 sanity check。",
            "",
            "## 五、产物",
            "",
            f"- `{out}/predictions.csv`",
            f"- `{out}/confusion_matrix.csv` / `confusion_matrix.png`",
            f"- `{out}/per_identity_metrics.csv`",
            f"- `{out}/errors.csv`",
            f"- `{out}/features.npz`",
            f"- `{out}/metrics.json`",
            f"- `{out}/validation.json`",
            f"- `{out}/run_metadata.json`",
            "",
            "---",
            "",
            "*本实验只读正式图库；未修改图片、Mask、身份表或审核记录；未训练 ReID 网络。*",
        ]
        REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
        print(f"报告：{REPORT_PATH}")
        print(f"accuracy={acc:.3f} balanced={balanced:.3f} nn={metrics['nn_1_test_accuracy']:.3f}")
    except BaseException as exc:
        run.finish("failed", error=f"{type(exc).__name__}: {exc}")
        raise


if __name__ == "__main__":
    main()
