#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""9_26 跨日期身份识别评估：冻结 09_reid_baseline 模型 + 现有特征 1-NN 对照。

不训练、不修改权重/图库/标签。输出：outputs/10_cross_date_925_926/
"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as T

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "scripts"))

import importlib.util as _ilu  # noqa: E402

_MODEL_SPEC = _ilu.spec_from_file_location(
    "train_reid_baseline",
    Path(__file__).resolve().parent.parent / "phase_d_features" / "05_train_reid_baseline.py",
)
_model_mod = _ilu.module_from_spec(_MODEL_SPEC)  # type: ignore[arg-type]
_MODEL_SPEC.loader.exec_module(_model_mod)  # type: ignore[union-attr]
ReIDModel = _model_mod.ReIDModel
from m1_3_phase_d_visual_database import extract_features  # noqa: E402

OUT = PROJECT / "outputs/10_cross_date_925_926"
WEIGHTS = PROJECT / "outputs/09_reid_baseline/best_model.pth"
GALLERY = OUT / "gallery_manifest.csv"
QUERY = OUT / "query_manifest.csv"
MANIFEST = OUT / "cross_date_manifest.csv"
OLD_FEATURES = PROJECT / "data/features/9_25_expanded/index/features.npz"
VAL_MANIFEST = PROJECT / "outputs/09_reid_baseline/val_manifest.csv"
TRAIN_MANIFEST = PROJECT / "outputs/09_reid_baseline/train_manifest.csv"

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
TRANSFORM = T.Compose([T.Resize((256, 256)), T.ToTensor(), T.Normalize(MEAN, STD)])


def read_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class EmbedDataset(Dataset):
    def __init__(self, rows: list[dict]):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        r = self.rows[idx]
        # 09 模型训练读取 masked_crops 的 RGB 通道（alpha 未参与合成），实际输入为带背景裁剪；
        # 跨日期推理优先使用 original_path 以保持与训练输入一致。
        p = Path(r.get("image_path") or r.get("original_path") or r.get("masked_path"))
        if not p.is_absolute():
            p = OUT / p
        img = Image.open(p).convert("RGB")
        return TRANSFORM(img), r["sample_id"]


@torch.no_grad()
def embed(model, rows, device):
    loader = DataLoader(EmbedDataset(rows), batch_size=32, shuffle=False, num_workers=2)
    embs, ids = [], []
    for imgs, sids in loader:
        imgs = imgs.to(device)
        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            _, emb, _ = model(imgs)
        embs.append(F.normalize(emb.float(), dim=1).cpu().numpy())
        ids.extend(sids)
    return np.concatenate(embs), ids


def evaluate(sim: np.ndarray, q_rows: list[dict], g_rows: list[dict]) -> dict:
    n_q = len(q_rows)
    correct1 = correct5 = 0
    aps = []
    preds = []
    for i, q in enumerate(q_rows):
        scores = sim[i]
        order = np.argsort(-scores)
        top1 = g_rows[order[0]]
        top5_ids = {g_rows[j]["ear_id"] for j in order[:5]}
        relevant = np.array([g["ear_id"] == q["ear_id"] for g in g_rows])
        hits = relevant[order]
        if hits.sum() == 0:
            ap = 0.0
            aps.append(0.0)
        else:
            cum = np.cumsum(hits)
            precision = cum / np.arange(1, len(hits) + 1)
            ap = float((precision * hits).sum() / hits.sum())
            aps.append(ap)
        if top1["ear_id"] == q["ear_id"]:
            correct1 += 1
        if q["ear_id"] in top5_ids:
            correct5 += 1
        rank = int(np.where(np.array([g_rows[j]["ear_id"] for j in order]) == q["ear_id"])[0][0]) + 1
        preds.append({
            "query": q, "top1": top1, "score": float(scores[order[0]]),
            "rank": rank, "correct1": top1["ear_id"] == q["ear_id"],
            "top5": [g_rows[j]["ear_id"] for j in order[:5]], "ap": ap,
        })
    return {
        "n_queries": n_q, "rank1": correct1 / n_q if n_q else 0.0,
        "rank5": correct5 / n_q if n_q else 0.0,
        "map": float(np.mean(aps)) if aps else 0.0, "preds": preds,
    }


def build_model(device):
    ckpt = torch.load(WEIGHTS, map_location="cpu", weights_only=False)
    labels = ckpt["label_map"]
    model = ReIDModel(len(labels), embedding_dim=ckpt.get("embedding_dim", 512))
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return model, ckpt


def main() -> int:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)
    query_rows = read_csv(QUERY)
    gallery_rows = read_csv(GALLERY)
    manifest = read_csv(MANIFEST)
    if not query_rows:
        print("ERROR: query_manifest.csv 为空")
        return 1
    print(f"gallery={len(gallery_rows)} queries={len(query_rows)}")

    model, ckpt = build_model(device)
    g_emb, g_ids = embed(model, gallery_rows, device)
    q_emb, q_ids = embed(model, query_rows, device)
    g_rows = [gallery_rows[g_ids.index(s)] for s in g_ids]
    q_rows = [query_rows[q_ids.index(s)] for s in q_ids]
    model_metrics = evaluate(q_emb @ g_emb.T, q_rows, g_rows)

    # 复现性检查：9_25 验证集应与 09 报告一致
    sanity = None
    if VAL_MANIFEST.is_file() and TRAIN_MANIFEST.is_file():
        tr = read_csv(TRAIN_MANIFEST)
        va = read_csv(VAL_MANIFEST)
        tr_emb, tr_ids = embed(model, tr, device)
        va_emb, va_ids = embed(model, va, device)
        tr_rows = [tr[tr_ids.index(s)] for s in tr_ids]
        va_rows = [va[va_ids.index(s)] for s in va_ids]
        s = evaluate(va_emb @ tr_emb.T, va_rows, tr_rows)
        sanity = {"rank1": s["rank1"], "map": s["map"], "n": s["n_queries"]}

    # 现有特征 1-NN
    d = np.load(OLD_FEATURES, allow_pickle=True)
    X = np.nan_to_num(np.asarray(d["X"], dtype=np.float32))
    ids = [str(x) for x in d["sample_ids"]]
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    X = X / norms
    old = {sid: X[i] for i, sid in enumerate(ids)}
    g_base = np.stack([old[r["sample_id"]] for r in g_rows])

    q_base = []
    for r in q_rows:
        crop = cv2.imread(str(OUT / r["original_path"]))
        mask = cv2.imread(str(OUT / r["mask_path"]), cv2.IMREAD_GRAYSCALE)
        if crop is None or mask is None:
            raise RuntimeError(f"missing image for {r['sample_id']}")
        vec, _ = extract_features(crop, mask)
        q_base.append(vec)
    q_base = np.stack(q_base)
    q_base = q_base / np.maximum(np.linalg.norm(q_base, axis=1, keepdims=True), 1e-12)
    base_metrics = evaluate(q_base @ g_base.T, q_rows, g_rows)

    # 每身份指标
    ears = sorted({r["ear_id"] for r in q_rows})
    per_rows = []
    for ear in ears:
        idx = [i for i, r in enumerate(q_rows) if r["ear_id"] == ear]
        m1 = sum(1 for i in idx if model_metrics["preds"][i]["correct1"])
        m5 = sum(1 for i in idx if q_rows[i]["ear_id"] in model_metrics["preds"][i]["top5"])
        b1 = sum(1 for i in idx if base_metrics["preds"][i]["correct1"])
        b5 = sum(1 for i in idx if q_rows[i]["ear_id"] in base_metrics["preds"][i]["top5"])
        per_rows.append({
            "ear_id": ear, "queries": len(idx),
            "model_correct_rank1": m1, "model_rank1": round(m1 / len(idx), 6),
            "model_rank5": round(m5 / len(idx), 6),
            "model_map": round(float(np.mean([model_metrics["preds"][i]["ap"] for i in idx])), 6),
            "baseline_correct_rank1": b1, "baseline_rank1": round(b1 / len(idx), 6),
            "baseline_rank5": round(b5 / len(idx), 6),
            "top1_errors": ";".join(sorted({model_metrics["preds"][i]["top1"]["ear_id"]
                                            for i in idx if not model_metrics["preds"][i]["correct1"]})) or "",
        })
    write_csv(OUT / "per_identity_metrics.csv", per_rows,
              ["ear_id", "queries", "model_correct_rank1", "model_rank1", "model_rank5",
               "model_map", "baseline_correct_rank1", "baseline_rank1", "baseline_rank5",
               "top1_errors"])

    # 预测明细
    pred_rows = []
    for m in [("resnet50_gem", model_metrics), ("existing_feature_1nn", base_metrics)]:
        method, met = m
        for p in met["preds"]:
            q = p["query"]
            pred_rows.append({
                "method": method, "sample_id": q["sample_id"], "ear_id": q["ear_id"],
                "cow_track_id": q["cow_track_id"], "ear_track_id": q["ear_track_id"],
                "frame_idx": q["frame_idx"], "ocr_conf": q["ocr_conf"],
                "predicted_ear_id": p["top1"]["ear_id"],
                "predicted_sample_id": p["top1"]["sample_id"],
                "cosine": round(p["score"], 6), "rank_of_true": p["rank"],
                "top5_ear_ids": "|".join(p["top5"]), "correct_rank1": str(p["correct1"]).lower(),
                "quality_status": q.get("quality_status", ""),
            })
    write_csv(OUT / "cross_date_predictions.csv", pred_rows,
              ["method", "sample_id", "ear_id", "cow_track_id", "ear_track_id", "frame_idx",
               "ocr_conf", "predicted_ear_id", "predicted_sample_id", "cosine", "rank_of_true",
               "top5_ear_ids", "correct_rank1", "quality_status"])

    # 混淆矩阵
    all_ears = sorted({g["ear_id"] for g in g_rows})
    row_idx = {e: i for i, e in enumerate(ears)}
    col_idx = {e: i for i, e in enumerate(all_ears)}
    cm = np.zeros((len(ears), len(all_ears)), dtype=int)
    for i, p in enumerate(model_metrics["preds"]):
        cm[row_idx[q_rows[i]["ear_id"]], col_idx[p["top1"]["ear_id"]]] += 1
    fig, ax = plt.subplots(figsize=(12, 3.6))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(all_ears)))
    ax.set_yticks(range(len(ears)))
    ax.set_xticklabels(all_ears, rotation=45, ha="right")
    ax.set_yticklabels(ears)
    ax.set_xlabel("Predicted Ear ID (9_25 gallery)")
    ax.set_ylabel("True Ear ID (9_26 query)")
    ax.set_title("Cross-date 9_25 -> 9_26 confusion (frozen ResNet50+GeM)")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if cm[i, j]:
                ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() * 0.6 else "#1f2430", fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    fig.tight_layout()
    fig.savefig(OUT / "cross_date_confusion_matrix.png", dpi=150)
    plt.close(fig)

    # 样本统计
    status = Counter(r["status"] for r in manifest)
    uncertain_reason = Counter()
    for r in manifest:
        if r["status"] != "formal":
            for reason in (r.get("quality_reason") or "unknown").split(";"):
                if reason:
                    uncertain_reason[reason] += 1
    formal_by_ear = Counter(r["ear_id"] for r in query_rows)
    missing_925 = sorted(set(all_ears) - {r["ear_id"] for r in query_rows})
    c0827 = sum(1 for r in q_rows if r["ear_id"] == "0827")
    c0795 = sum(1 for r in q_rows if r["ear_id"] == "0795")
    to0827 = sum(1 for i, p in enumerate(model_metrics["preds"])
                  if q_rows[i]["ear_id"] == "0795" and p["top1"]["ear_id"] == "0827")

    method_rows = [
        {"method": "existing_feature_1nn", "rank1": round(base_metrics["rank1"], 6),
         "rank5": round(base_metrics["rank5"], 6), "mAP": round(base_metrics["map"], 6),
         "n_queries": base_metrics["n_queries"]},
        {"method": "resnet50_gem_frozen", "rank1": round(model_metrics["rank1"], 6),
         "rank5": round(model_metrics["rank5"], 6), "mAP": round(model_metrics["map"], 6),
         "n_queries": model_metrics["n_queries"]},
    ]
    write_csv(OUT / "method_comparison.csv", method_rows,
              ["method", "rank1", "rank5", "mAP", "n_queries"])

    lines = [
        "# 9_26 跨日期身份识别评估（冻结第一版模型）",
        "",
        f"生成时间：{datetime.now().astimezone().isoformat(timespec='seconds')}",
        "",
        "## 1. 数据可用性",
        "",
        f"- 9_25 图库身份（来自 09_reid_baseline 训练集）：{len(all_ears)} 个，样本 {len(g_rows)} 条。",
        f"- 9_26 有可靠耳标证据且出现在图库中的身份：{len(ears)} 个（{', '.join(ears)}）。",
        f"- **9_26 缺失证据的 9_25 身份（{len(missing_925)} 个）**：{', '.join(missing_925)}。",
        "- 缺失原因：9_26 全视频耳标检测/OCR 候选中未出现这些编号的可靠读数，无法构建真实 Query，未强行补齐。",
        "",
        "## 2. Gallery / Query 构建",
        "",
        f"- Gallery：9_25 训练集 {len(g_rows)} 条，{len(all_ears)} 个身份（不修改原图库）。",
        f"- Query：9_26 正式样本 {len(q_rows)} 条，按 Ear ID："
        + "，".join(f"{e}={n}" for e, n in sorted(formal_by_ear.items())) + "。",
        "- Query 生成：复用已有 9_26 耳标 OCR 记录（未重跑全视频 OCR）；牛体跟踪仅使用牛体检测器 + IoU 跟踪，与耳标是否可见无关；只有耳标 bbox 唯一落在牛体框内、且牛体未贴边被截断的样本才进入正式指标，近距离头部关联与歧义绑定一律归入可疑样本。",
        "- 每身份身份判定：≥2 条独立耳标轨迹、≥3 个高置信帧、4 位读数占优 ≥70%。",
        f"- 未进入正式指标的 9_26 样本：{status.get('uncertain', 0)} 条，原因："
        + (", ".join(f"{k}={v}" for k, v in uncertain_reason.most_common()) or "无") + "。",
        "",
        "## 3. 评估协议",
        "",
        "- 模型：`outputs/09_reid_baseline/best_model.pth`（冻结，不训练、不调参）。",
        f"- 权重 SHA256：`{sha256(WEIGHTS)}`。",
        "- Embedding：分类头之前的 512 维 BNNeck 特征，L2 归一化，余弦相似度。",
        "- 输入一致性：09 训练读取 `masked_crops` 的 RGB 通道（PNG alpha 未被合成），实际输入为带背景的牛体裁剪；"
        "因此跨日期推理同样使用 `original_path` 裁剪，而不是白底合成图。",
        "- 对照：9_25 图库原有 107 维手工花纹特征 1-NN（训练时手工特征使用了 Mask）。",
        "- 指标：Rank-1、Rank-5（图库身份数 13，满足 ≥5）、mAP。",
        "",
        "## 4. 总体结果",
        "",
        "| 方法 | Rank-1 | Rank-5 | mAP | Query 数 |",
        "|---|---:|---:|---:|---:|",
        f"| 现有特征 1-NN | {base_metrics['rank1']:.4f} | {base_metrics['rank5']:.4f} | {base_metrics['map']:.4f} | {base_metrics['n_queries']} |",
        f"| ResNet50+GeM（冻结） | {model_metrics['rank1']:.4f} | {model_metrics['rank5']:.4f} | {model_metrics['map']:.4f} | {model_metrics['n_queries']} |",
        "",
    ]
    if sanity:
        lines += [
            f"- 模型复现性检查（9_25 验证集）：Rank-1 {sanity['rank1']:.4f}，mAP {sanity['map']:.4f}，"
            f"与 09_reid_baseline 报告的 0.8438 / 0.8566 对照。",
            "",
        ]
    lines += [
        "## 5. 每个身份结果",
        "",
        "| Ear ID | Query | 模型正确 | 模型 Rank-1 | 模型 Rank-5 | 基线正确 | 基线 Rank-1 | 主要误判 |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in per_rows:
        lines.append(f"| {r['ear_id']} | {r['queries']} | {r['model_correct_rank1']} | "
                     f"{r['model_rank1']} | {r['model_rank5']} | {r['baseline_correct_rank1']} | "
                     f"{r['baseline_rank1']} | {r['top1_errors'] or '—'} |")

    lines += [
        "",
        "## 6. 重点身份与混淆",
        "",
        f"- 0827 ↔ 0795：9_26 中 0827 的可靠 Query 数为 **{c0827}**，0795 为 **{c0795}**；"
        f"0795 被判为 0827 的数量为 **{to0827}**。由于 9_26 无 0827 证据，双向跨日期混淆无法测量。",
        "- 0675、0716：9_26 中无可靠耳标证据，无法评估。",
        "- 0696：弱 ID，结果见上表；9_26 仅少量 Query，指标波动大。",
        "",
        "## 7. 未计入指标的样本",
        "",
        f"- 共 {status.get('uncertain', 0)} 条，按原因："
        + (", ".join(f"{k}={v}" for k, v in uncertain_reason.most_common()) or "无") + "。",
        "- 这些样本保留在 `cross_date_manifest.csv` / `uncertain_queries.csv`，不进入准确率。",
        "",
        "## 8. 限制",
        "",
        "- 只有 4 个身份具备 9_26 可靠证据，跨日期结论仅覆盖这 4 个身份，不能外推到 9_25 全部 13 个训练身份。",
        "- 正式 Query 仅 17 条，单条样本对指标影响约 5.9 个百分点，结果波动大。",
        "- 第一版模型训练读取 `masked_crops` 的 RGB 通道，PNG alpha 未参与合成，实际学习的是带背景裁剪，可能包含日期相关背景线索；本轮按要求不重训，因此结果反映该冻结模型的真实跨日期表现。",
        "- Query 由单视频 9_26 的稀疏帧构建，牛体跟踪为 IoU 跟踪（stride 10），Track 可能碎片化，但未使用耳标连续性。",
        "- 图像域差异（日期、光照、牛体姿态）会同时影响模型与基线，结果应视为第一版跨日期参考。",
        "",
        "## 9. 产物",
        "",
        "- `cross_date_manifest.csv` / `gallery_manifest.csv` / `query_manifest.csv` / `uncertain_queries.csv`",
        "- `cross_date_predictions.csv` / `per_identity_metrics.csv` / `method_comparison.csv`",
        "- `cross_date_confusion_matrix.png` / `cross_date_evaluation.md`",
        "- `queries/`（牛体原图、Mask、叠加图）/ `evidence_frames/`（绑定预览）",
        "",
    ]
    (OUT / "cross_date_evaluation.md").write_text("\n".join(lines), encoding="utf-8")

    print("\n=== CROSS-DATE RESULT ===")
    print(f"identities={len(ears)} queries={len(q_rows)} gallery={len(g_rows)}")
    print(f"model: rank1={model_metrics['rank1']:.4f} rank5={model_metrics['rank5']:.4f} mAP={model_metrics['map']:.4f}")
    print(f"baseline: rank1={base_metrics['rank1']:.4f} rank5={base_metrics['rank5']:.4f} mAP={base_metrics['map']:.4f}")
    print(f"uncertain={status.get('uncertain', 0)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
