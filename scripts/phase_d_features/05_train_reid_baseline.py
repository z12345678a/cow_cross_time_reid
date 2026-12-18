#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""09_reid_baseline：ResNet50 + GeM 奶牛花纹 ReID 第一轮训练与 Track-disjoint 评估。

只读图库/特征，不修改任何原始数据；全部产物写入 outputs/09_reid_baseline/。

用法示例：
    python scripts/phase_d_features/05_train_reid_baseline.py --epochs 60 --batch-p 6 --batch-k 4
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Sampler
from torch.utils.tensorboard import SummaryWriter
import torchvision.transforms as T
from torchvision.models import resnet50, ResNet50_Weights

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import yaml

PROJECT = Path(__file__).resolve().parents[1]
OUT = PROJECT / "outputs/09_reid_baseline"
TRAIN_MANIFEST = OUT / "train_manifest.csv"
VAL_MANIFEST = OUT / "val_manifest.csv"
SPLIT_SUMMARY = OUT / "split_summary.csv"
FEATURES = PROJECT / "data/features/9_25_expanded/index/features.npz"

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
ADJACENT_FRAMES = 25


def read_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class ManifestDataset(Dataset):
    def __init__(self, rows: list[dict], transform):
        self.rows = rows
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]
        img = Image.open(row["image_path"]).convert("RGB")
        return (self.transform(img), int(row["label"]), row["sample_id"])


class PKSampler(Sampler):
    """每个 batch 采样 P 个身份、每个身份 K 个样本（不足时重复采样）。"""

    def __init__(self, labels: list[int], p: int, k: int, seed: int = 42):
        self.p = p
        self.k = k
        self.seed = seed
        self.epoch = 0
        self.by_label = defaultdict(list)
        for i, lab in enumerate(labels):
            self.by_label[lab].append(i)
        self.labels = sorted(self.by_label)
        self.n_batches = max(1, int(math.ceil(len(labels) / (p * k))))

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        for _ in range(self.n_batches):
            chosen = rng.sample(self.labels, min(self.p, len(self.labels)))
            batch = []
            for lab in chosen:
                pool = self.by_label[lab]
                if len(pool) >= self.k:
                    batch.extend(rng.sample(pool, self.k))
                else:
                    batch.extend(rng.choice(pool) for _ in range(self.k))
            yield batch


class GeM(nn.Module):
    def __init__(self, p: float = 3.0, eps: float = 1e-6):
        super().__init__()
        self.p = nn.Parameter(torch.tensor(p))
        self.eps = eps

    def forward(self, x):
        x = x.clamp(min=self.eps).pow(self.p)
        x = F.avg_pool2d(x, (x.size(-2), x.size(-1))).pow(1.0 / self.p)
        return x.flatten(1)


class ReIDModel(nn.Module):
    def __init__(self, num_classes: int, embedding_dim: int = 512):
        super().__init__()
        net = resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)
        feat_dim = net.fc.in_features
        # 去掉全局平均池化与 FC，保留空间特征图供 GeM 使用
        self.backbone = nn.Sequential(*list(net.children())[:-2])
        self.gem = GeM()
        self.bnneck = nn.BatchNorm1d(feat_dim)
        self.embed = nn.Linear(feat_dim, embedding_dim, bias=False)
        self.bn = nn.BatchNorm1d(embedding_dim)
        self.classifier = nn.Linear(embedding_dim, num_classes, bias=False)

    def forward(self, x):
        f = self.backbone(x)
        f = self.gem(f)
        f = self.bnneck(f)
        triplet_feat = F.normalize(f, dim=1)
        emb = self.bn(self.embed(f))
        logits = self.classifier(emb)
        return triplet_feat, emb, logits


def euclidean_dist(x, y):
    m, n = x.size(0), y.size(0)
    xx = torch.pow(x, 2).sum(1, keepdim=True).expand(m, n)
    yy = torch.pow(y, 2).sum(1, keepdim=True).expand(n, m).t()
    dist = xx + yy - 2 * x @ y.t()
    return dist.clamp(min=1e-12).sqrt()


def batch_hard_triplet(feats: torch.Tensor, labels: torch.Tensor, margin: float) -> torch.Tensor:
    dist = euclidean_dist(feats, feats)
    same = labels.unsqueeze(0) == labels.unsqueeze(1)
    diff = ~same
    pos = dist.clone()
    pos[~same] = -1e4
    hardest_pos = pos.max(dim=1)[0]
    neg = dist.clone()
    neg[~diff] = 1e4
    hardest_neg = neg.min(dim=1)[0]
    valid = (same.sum(dim=1) > 1) & (diff.sum(dim=1) > 0)
    if not valid.any():
        return feats.sum() * 0.0
    loss = F.relu(hardest_pos - hardest_neg + margin)
    return loss[valid].mean()


@torch.no_grad()
def extract_embeddings(model, loader, device):
    model.eval()
    embs, logits, sids, labels = [], [], [], []
    for imgs, labs, ids in loader:
        imgs = imgs.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            _, emb, logit = model(imgs)
        embs.append(F.normalize(emb.float(), dim=1).cpu())
        logits.append(logit.float().cpu())
        sids.extend(ids)
        labels.append(labs)
    return (torch.cat(embs).numpy(), torch.cat(logits).numpy(),
            sids, torch.cat(labels).numpy())


def retrieval_metrics(q_emb, q_meta, g_emb, g_meta, exclude_adjacent: int = ADJACENT_FRAMES):
    """Track-disjoint 检索：排除同 Track、相邻帧；返回 Rank-1、mAP 和预测。"""
    sim = q_emb @ g_emb.T
    n_q, n_g = sim.shape
    invalid = np.zeros_like(sim, dtype=bool)
    for i, q in enumerate(q_meta):
        for j, g in enumerate(g_meta):
            if q["track_id"] == g["track_id"]:
                invalid[i, j] = True
            elif abs(int(q["frame_idx"]) - int(g["frame_idx"])) <= exclude_adjacent:
                invalid[i, j] = True
            elif q["sample_id"] == g["sample_id"]:
                invalid[i, j] = True

    rank1 = 0
    scored = 0
    aps = []
    preds = []
    for i, q in enumerate(q_meta):
        scores = sim[i].copy()
        scores[invalid[i]] = -1e9
        order = np.argsort(-scores)
        if scores[order[0]] <= -1e8:
            preds.append({"query": q, "pred": None, "score": None, "scored": False})
            continue
        pred = g_meta[order[0]]
        relevant = np.array([g["ear_id"] == q["ear_id"] for g in g_meta]) & ~invalid[i]
        if relevant.sum() == 0:
            preds.append({"query": q, "pred": pred, "score": float(scores[order[0]]), "scored": False})
            continue
        scored += 1
        if pred["ear_id"] == q["ear_id"]:
            rank1 += 1
        rel_sorted = relevant[order]
        cum = np.cumsum(rel_sorted)
        precision = cum / np.arange(1, len(rel_sorted) + 1)
        aps.append(float((precision * rel_sorted).sum() / rel_sorted.sum()))
        preds.append({"query": q, "pred": pred, "score": float(scores[order[0]]), "scored": True})
    return {
        "rank1": rank1 / scored if scored else 0.0,
        "map": float(np.mean(aps)) if aps else 0.0,
        "n_scored": scored,
        "n_queries": n_q,
        "preds": preds,
    }


def load_existing_features() -> dict[str, np.ndarray]:
    d = np.load(FEATURES, allow_pickle=True)
    X = np.nan_to_num(np.asarray(d["X"], dtype=np.float32))
    ids = [str(x) for x in d["sample_ids"]]
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    X = X / norms
    return {sid: X[i] for i, sid in enumerate(ids)}


def baseline_metrics(train_rows, val_rows, exclude_adjacent=ADJACENT_FRAMES):
    feats = load_existing_features()
    g_meta = [r for r in train_rows if r["sample_id"] in feats]
    q_meta = [r for r in val_rows if r["sample_id"] in feats]
    g_emb = np.stack([feats[r["sample_id"]] for r in g_meta])
    q_emb = np.stack([feats[r["sample_id"]] for r in q_meta])
    return retrieval_metrics(q_emb, q_meta, g_emb, g_meta, exclude_adjacent), q_emb, q_meta


def confusion_matrix(preds, labels: list[str]):
    idx = {e: i for i, e in enumerate(labels)}
    cm = np.zeros((len(labels), len(labels)), dtype=int)
    skipped = 0
    for p in preds:
        if p["pred"] is None:
            continue
        q, g = p["query"], p["pred"]
        if q["ear_id"] in idx and g["ear_id"] in idx:
            cm[idx[q["ear_id"]], idx[g["ear_id"]]] += 1
        else:
            skipped += 1
    return cm, skipped


def plot_confusion(cm, labels, path: Path):
    fig, ax = plt.subplots(figsize=(10.5, 8.5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted Ear ID")
    ax.set_ylabel("True Ear ID")
    ax.set_title("09_reid_baseline validation confusion matrix (Track-disjoint)")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if cm[i, j]:
                ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() * 0.6 else "#1f2430", fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def per_identity_table(meta, preds):
    stats = defaultdict(lambda: {"queries": 0, "correct": 0, "scored": 0})
    for p in preds:
        q = p["query"]
        stats[q["ear_id"]]["queries"] += 1
        if not p["scored"]:
            continue
        stats[q["ear_id"]]["scored"] += 1
        if p["pred"] and p["pred"]["ear_id"] == q["ear_id"]:
            stats[q["ear_id"]]["correct"] += 1
    return stats


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch-p", type=int, default=6)
    ap.add_argument("--batch-k", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=5e-4)
    ap.add_argument("--warmup-epochs", type=int, default=5)
    ap.add_argument("--margin", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--smoke", action="store_true", help="只跑 2 个 epoch 做流程自检")
    args = ap.parse_args()
    if args.smoke:
        args.epochs = 2

    set_seed(args.seed)
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    train_rows = read_csv(TRAIN_MANIFEST)
    val_rows = read_csv(VAL_MANIFEST)
    split_rows = read_csv(SPLIT_SUMMARY)
    if not train_rows or not val_rows:
        print("ERROR: manifests 为空，先运行 build_reid_manifests.py")
        return 1

    train_labels = sorted({int(r["label"]) for r in train_rows})
    label_map = {}
    for r in split_rows:
        if r["eligible"] == "true":
            label_map[r["ear_id"]] = None
    for r in train_rows:
        label_map[r["ear_id"]] = int(r["label"])
    idx_to_ear = {v: k for k, v in label_map.items()}
    ear_order = [idx_to_ear[i] for i in sorted(idx_to_ear)]
    num_classes = len(ear_order)
    train_tracks = len({r["track_id"] for r in train_rows})
    val_tracks = len({r["track_id"] for r in val_rows})
    print(f"identities={num_classes} train={len(train_rows)} val={len(val_rows)} "
          f"train_tracks={train_tracks} val_tracks={val_tracks}")

    train_tf = T.Compose([
        T.RandomResizedCrop(256, scale=(0.65, 1.0), ratio=(0.8, 1.25)),
        T.RandomHorizontalFlip(0.5),
        T.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.10, hue=0.03),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        T.RandomErasing(p=0.3, scale=(0.02, 0.10), value="random"),
    ])
    val_tf = T.Compose([
        T.Resize((256, 256)),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    train_ds = ManifestDataset(train_rows, train_tf)
    val_ds = ManifestDataset(val_rows, val_tf)
    labels = [int(r["label"]) for r in train_rows]
    sampler = PKSampler(labels, args.batch_p, args.batch_k, seed=args.seed)
    train_loader = DataLoader(train_ds, batch_sampler=sampler, num_workers=args.num_workers,
                              pin_memory=True, drop_last=False)
    gallery_loader = DataLoader(ManifestDataset(train_rows, val_tf), batch_size=32,
                                shuffle=False, num_workers=args.num_workers, pin_memory=True)
    query_loader = DataLoader(val_ds, batch_size=32, shuffle=False,
                              num_workers=args.num_workers, pin_memory=True)

    model = ReIDModel(num_classes, embedding_dim=512).to(device)
    criterion_ce = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    def lr_lambda(epoch):
        if epoch < args.warmup_epochs:
            return (epoch + 1) / max(1, args.warmup_epochs)
        progress = (epoch - args.warmup_epochs) / max(1, args.epochs - args.warmup_epochs)
        return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    writer = SummaryWriter(log_dir=str(OUT / "tensorboard"))

    log_rows = []
    best = {"epoch": -1, "map": -1.0, "rank1": 0.0, "state": None}
    t0 = time.time()
    for epoch in range(args.epochs):
        sampler.set_epoch(epoch)
        model.train()
        ep_loss, ep_ce, ep_tri, n_batches = 0.0, 0.0, 0.0, 0
        for imgs, labs, _ in train_loader:
            imgs = imgs.to(device, non_blocking=True)
            labs = labs.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                triplet_feat, emb, logits = model(imgs)
                loss_ce = criterion_ce(logits, labs)
                loss_tri = batch_hard_triplet(triplet_feat, labs, args.margin)
                loss = loss_ce + loss_tri
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
            ep_loss += loss.item()
            ep_ce += loss_ce.item()
            ep_tri += loss_tri.item()
            n_batches += 1

        model.eval()
        g_emb, g_logits, g_sids, g_labs = extract_embeddings(model, gallery_loader, device)
        q_emb, q_logits, q_sids, q_labs = extract_embeddings(model, query_loader, device)
        g_meta = [r for r in train_rows if r["sample_id"] in set(g_sids)]
        q_meta = [r for r in val_rows if r["sample_id"] in set(q_sids)]
        metrics = retrieval_metrics(q_emb, q_meta, g_emb, g_meta)
        val_loss = float(F.cross_entropy(torch.from_numpy(q_logits),
                                         torch.from_numpy(q_labs)).item())

        hq = [i for i, r in enumerate(q_meta) if r["high_quality"] == "true"]
        if hq:
            hm = retrieval_metrics(q_emb[hq], [q_meta[i] for i in hq], g_emb, g_meta)
            hq_rank1, hq_map = hm["rank1"], hm["map"]
        else:
            hq_rank1, hq_map = 0.0, 0.0

        lr_now = optimizer.param_groups[0]["lr"]
        log_rows.append({
            "epoch": epoch + 1,
            "lr": round(lr_now, 8),
            "train_loss": round(ep_loss / max(1, n_batches), 6),
            "ce_loss": round(ep_ce / max(1, n_batches), 6),
            "triplet_loss": round(ep_tri / max(1, n_batches), 6),
            "val_ce_loss": round(val_loss, 6),
            "rank1": round(metrics["rank1"], 6),
            "mAP": round(metrics["map"], 6),
            "rank1_high_quality": round(hq_rank1, 6),
            "mAP_high_quality": round(hq_map, 6),
            "n_val_scored": metrics["n_scored"],
            "elapsed_sec": round(time.time() - t0, 2),
        })
        writer.add_scalar("loss/train", ep_loss / max(1, n_batches), epoch + 1)
        writer.add_scalar("loss/ce", ep_ce / max(1, n_batches), epoch + 1)
        writer.add_scalar("loss/triplet", ep_tri / max(1, n_batches), epoch + 1)
        writer.add_scalar("val/loss", val_loss, epoch + 1)
        writer.add_scalar("val/rank1", metrics["rank1"], epoch + 1)
        writer.add_scalar("val/mAP", metrics["map"], epoch + 1)
        writer.add_scalar("val/rank1_hq", hq_rank1, epoch + 1)
        writer.add_scalar("val/mAP_hq", hq_map, epoch + 1)

        print(f"epoch {epoch+1:03d}/{args.epochs} loss={ep_loss/max(1,n_batches):.4f} "
              f"ce={ep_ce/max(1,n_batches):.4f} tri={ep_tri/max(1,n_batches):.4f} "
              f"val_ce={val_loss:.4f} rank1={metrics['rank1']:.4f} mAP={metrics['map']:.4f} "
              f"hq_rank1={hq_rank1:.4f} hq_mAP={hq_map:.4f}")

        if metrics["map"] > best["map"] or (
                abs(metrics["map"] - best["map"]) < 1e-9 and metrics["rank1"] > best["rank1"]):
            best = {
                "epoch": epoch + 1,
                "map": metrics["map"],
                "rank1": metrics["rank1"],
                "hq_map": hq_map,
                "hq_rank1": hq_rank1,
                "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
            }
        scheduler.step()

    writer.close()
    write_csv(OUT / "training_log.csv", log_rows,
              ["epoch", "lr", "train_loss", "ce_loss", "triplet_loss", "val_ce_loss",
               "rank1", "mAP", "rank1_high_quality", "mAP_high_quality",
               "n_val_scored", "elapsed_sec"])

    torch.save({
        "state_dict": best["state"],
        "label_map": label_map,
        "embedding_dim": 512,
        "backbone": "resnet50",
        "pooling": "GeM",
        "input_size": 256,
        "epoch": best["epoch"],
        "val_rank1": best["rank1"],
        "val_map": best["map"],
    }, OUT / "best_model.pth")

    # 用最佳权重重新提取，生成最终指标与混淆矩阵
    model.load_state_dict(best["state"])
    model.eval()
    g_emb, _, _, _ = extract_embeddings(model, gallery_loader, device)
    q_emb, q_logits, _, _ = extract_embeddings(model, query_loader, device)
    g_meta = [r for r in train_rows]
    q_meta = [r for r in val_rows]
    model_metrics = retrieval_metrics(q_emb, q_meta, g_emb, g_meta)
    hq = [i for i, r in enumerate(q_meta) if r["high_quality"] == "true"]
    hq_metrics = retrieval_metrics(q_emb[hq], [q_meta[i] for i in hq], g_emb, g_meta) if hq else {
        "rank1": 0.0, "map": 0.0, "preds": [], "n_scored": 0, "n_queries": 0}

    base_metrics, _, _ = baseline_metrics(train_rows, val_rows)
    base_hq = retrieval_metrics(
        np.stack([load_existing_features()[r["sample_id"]] for r in [q_meta[i] for i in hq]]),
        [q_meta[i] for i in hq],
        np.stack([load_existing_features()[r["sample_id"]] for r in train_rows]),
        train_rows) if hq else {"rank1": 0.0, "map": 0.0}

    cm, skipped = confusion_matrix(model_metrics["preds"], ear_order)
    plot_confusion(cm, ear_order, OUT / "confusion_matrix.png")

    # 指标明细
    model_stats = per_identity_table(q_meta, model_metrics["preds"])
    base_stats = per_identity_table(q_meta, base_metrics["preds"])
    per_rows = []
    for ear in ear_order:
        ms = model_stats[ear]
        bs = base_stats[ear]
        per_rows.append({
            "ear_id": ear,
            "val_queries": ms["queries"],
            "scored": ms["scored"],
            "model_correct": ms["correct"],
            "model_rank1": round(ms["correct"] / ms["scored"], 6) if ms["scored"] else "",
            "baseline_correct": bs["correct"],
            "baseline_rank1": round(bs["correct"] / bs["scored"], 6) if bs["scored"] else "",
        })
    write_csv(OUT / "per_identity_metrics.csv", per_rows,
              ["ear_id", "val_queries", "scored", "model_correct", "model_rank1",
               "baseline_correct", "baseline_rank1"])
    write_csv(OUT / "baseline_vs_model.csv", [
        {"method": "existing_feature_1nn", "subset": "all_val", "rank1": round(base_metrics["rank1"], 6),
         "mAP": round(base_metrics["map"], 6), "n_scored": base_metrics["n_scored"]},
        {"method": "existing_feature_1nn", "subset": "high_quality_val",
         "rank1": round(base_hq["rank1"], 6), "mAP": round(base_hq["map"], 6),
         "n_scored": base_hq.get("n_scored", 0)},
        {"method": "resnet50_gem", "subset": "all_val", "rank1": round(model_metrics["rank1"], 6),
         "mAP": round(model_metrics["map"], 6), "n_scored": model_metrics["n_scored"]},
        {"method": "resnet50_gem", "subset": "high_quality_val",
         "rank1": round(hq_metrics["rank1"], 6), "mAP": round(hq_metrics["map"], 6),
         "n_scored": hq_metrics.get("n_scored", 0)},
    ], ["method", "subset", "rank1", "mAP", "n_scored"])

    pred_rows = []
    for p in model_metrics["preds"]:
        q = p["query"]
        pred_rows.append({
            "sample_id": q["sample_id"],
            "ear_id": q["ear_id"],
            "track_id": q["track_id"],
            "frame_idx": q["frame_idx"],
            "high_quality": q["high_quality"],
            "predicted_ear_id": p["pred"]["ear_id"] if p["pred"] else "",
            "predicted_sample_id": p["pred"]["sample_id"] if p["pred"] else "",
            "cosine": round(p["score"], 6) if p["score"] is not None else "",
            "correct": str(bool(p["pred"] and p["pred"]["ear_id"] == q["ear_id"])).lower(),
            "scored": str(p["scored"]).lower(),
        })
    write_csv(OUT / "val_predictions.csv", pred_rows,
              ["sample_id", "ear_id", "track_id", "frame_idx", "high_quality",
               "predicted_ear_id", "predicted_sample_id", "cosine", "correct", "scored"])

    # 配置
    config = {
        "experiment": "09_reid_baseline",
        "created": datetime.now().astimezone().isoformat(timespec="seconds"),
        "seed": args.seed,
        "data": {
            "gallery": "data/cow_visual_gallery/9_25_expanded",
            "input": "masked_crops",
            "manifest": "outputs/09_reid_baseline/dataset_manifest.csv",
            "train_samples": len(train_rows),
            "val_samples": len(val_rows),
            "identities": num_classes,
            "train_tracks": train_tracks,
            "val_tracks": val_tracks,
            "split": "track_disjoint",
            "unavailable_identities": [r["ear_id"] for r in split_rows if r["eligible"] != "true"],
        },
        "model": {
            "backbone": "resnet50",
            "pretrained": "imagenet1k_v1",
            "embedding_dim": 512,
            "pooling": {"type": "GeM", "p": 3.0, "learnable": True},
            "input_size": 256,
            "neck": "BNNeck",
        },
        "loss": {
            "cross_entropy": {"label_smoothing": 0.1, "weight": 1.0},
            "triplet": {"type": "batch_hard", "margin": args.margin, "distance": "euclidean_on_l2"},
        },
        "optimizer": {
            "name": "AdamW", "lr": args.lr, "weight_decay": args.weight_decay,
            "scheduler": "cosine_with_warmup", "warmup_epochs": args.warmup_epochs,
            "grad_clip": 5.0,
        },
        "training": {
            "epochs": args.epochs, "batch_p": args.batch_p, "batch_k": args.batch_k,
            "batch_size": args.batch_p * args.batch_k, "amp": True,
        },
        "augmentation": {
            "random_resized_crop": {"scale": [0.65, 1.0], "ratio": [0.8, 1.25]},
            "horizontal_flip": 0.5,
            "color_jitter": {"brightness": 0.15, "contrast": 0.15, "saturation": 0.10, "hue": 0.03},
            "random_erasing": {"p": 0.3, "scale": [0.02, 0.10]},
        },
        "evaluation": {
            "protocol": "track_disjoint", "exclude_adjacent_frames": ADJACENT_FRAMES,
            "metrics": ["rank1", "mAP"],
        },
        "best_epoch": best["epoch"],
        "best_val": {"rank1": best["rank1"], "mAP": best["map"],
                     "rank1_high_quality": best.get("hq_rank1", 0.0),
                     "mAP_high_quality": best.get("hq_map", 0.0)},
        "artifacts": {
            "weights": "outputs/09_reid_baseline/best_model.pth",
            "confusion_matrix": "outputs/09_reid_baseline/confusion_matrix.png",
        },
    }
    (OUT / "training_config.yaml").write_text(
        yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf-8")

    # 报告
    lines = [
        "# 09_reid_baseline：第一轮奶牛花纹 ReID 训练报告",
        "",
        f"生成时间：{config['created']}",
        "",
        "## 1. 数据与划分",
        "",
        "- 图库：`data/cow_visual_gallery/9_25_expanded/`（牛体 Mask 裁剪图，256×256 输入）",
        "- 划分单位：Track ID；同一 Track 不同时出现在训练集与验证集。",
        "- 训练集排除：非完整样本、背景污染 high、Mask 组件数 ≥ 4。",
        "- 验证集：验证 Track 上全部完整样本（不按质量挑选）。",
        "- 0827 与 0795 全程作为两个独立身份，未合并。",
        "",
        "| Ear ID | 总样本 | 高质量 | Track | 训练 Track | 验证 Track | 训练样本 | 验证样本 | 可评估 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for s in split_rows:
        lines.append(f"| {s['ear_id']} | {s['total_samples']} | {s['high_quality_samples']} | "
                     f"{s['unique_tracks']} | {s['train_tracks']} | {s['val_tracks']} | "
                     f"{s['train_samples']} | {s['val_samples']} | {s['eligible']} |")
    lines += [
        "",
        f"- 实际参与训练身份：{num_classes} 个（{', '.join(ear_order)}）",
        f"- 训练样本 {len(train_rows)}，训练 Track {train_tracks}；验证样本 {len(val_rows)}，验证 Track {val_tracks}。",
        "- 无法独立评估：" + "；".join(
            f"{r['ear_id']}（{r['reason']}）" for r in split_rows if r["eligible"] != "true"),
        "",
        "## 2. 模型与训练配置",
        "",
        "- Backbone：ResNet50（ImageNet1K 预训练），去掉全局池化与 FC，空间特征由 GeM 聚合。",
        "- Pooling：GeM（p 可学习，初始 3.0）。",
        "- Embedding：BNNeck → 512 维，评估时 L2 归一化。",
        "- Loss：Cross Entropy（label smoothing 0.1）+ Batch Hard Triplet（margin 0.3）。",
        "- 优化器：AdamW，lr 3e-4，weight decay 5e-4，cosine warmup，AMP。",
        f"- 训练：{args.epochs} epochs，PK 采样 P={args.batch_p}、K={args.batch_k}，输入 256×256。",
        "- 增强：RandomResizedCrop、水平翻转、轻度颜色抖动、RandomErasing；未使用旋转/剪切，避免破坏花纹结构。",
        "",
        "## 3. 验证结果（Track-disjoint）",
        "",
        "| 方法 | 子集 | Rank-1 | mAP | 已评估查询 |",
        "|---|---|---:|---:|---:|",
        f"| 现有特征 1-NN | 全部验证集 | {base_metrics['rank1']:.4f} | {base_metrics['map']:.4f} | {base_metrics['n_scored']} |",
        f"| 现有特征 1-NN | 高质量验证集 | {base_hq['rank1']:.4f} | {base_hq['map']:.4f} | {base_hq.get('n_scored', 0)} |",
        f"| ResNet50+GeM | 全部验证集 | {model_metrics['rank1']:.4f} | {model_metrics['map']:.4f} | {model_metrics['n_scored']} |",
        f"| ResNet50+GeM | 高质量验证集 | {hq_metrics['rank1']:.4f} | {hq_metrics['map']:.4f} | {hq_metrics.get('n_scored', 0)} |",
        "",
        f"- 最佳 epoch：{best['epoch']}（按验证集 mAP 选择）。",
        f"- 最终权重：`outputs/09_reid_baseline/best_model.pth`。",
        "",
        "### 每个身份 Rank-1",
        "",
        "| Ear ID | 验证查询 | 已评估 | 模型正确 | 模型 Rank-1 | 基线正确 | 基线 Rank-1 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in per_rows:
        lines.append(f"| {r['ear_id']} | {r['val_queries']} | {r['scored']} | {r['model_correct']} | "
                     f"{r['model_rank1']} | {r['baseline_correct']} | {r['baseline_rank1']} |")

    lines += ["", "### 主要混淆（模型预测）", ""]
    conf_pairs = []
    for i, te in enumerate(ear_order):
        for j, pe in enumerate(ear_order):
            if i != j and cm[i, j] > 0:
                conf_pairs.append((cm[i, j], te, pe))
    conf_pairs.sort(reverse=True)
    if conf_pairs:
        for c, te, pe in conf_pairs[:10]:
            lines.append(f"- {te} → {pe}: {c}")
    else:
        lines.append("- 无跨身份误判。")
    lines += [
        "",
        f"- 混淆矩阵见 `outputs/09_reid_baseline/confusion_matrix.png`（未计分查询 {skipped} 条）。",
        "",
        "## 4. 结论与限制",
        "",
        "- 本轮使用与 1-NN 基线完全相同的 Track-disjoint 验证集和相邻帧排除规则，可直接对比。",
        "- 数据规模较小（训练样本 138），第一轮结果用于验证流程与可分性，不代表最终精度。",
        "- 0675、0696 等低质量身份训练样本少，指标波动大，需结合人工核验结论再决定是否清洗。",
        "- 未修改原始图库、Mask、特征与标签；本轮不训练身份之外的任何检测/分割模块。",
        "",
        "## 5. 产物",
        "",
        "- `dataset_manifest.csv` / `train_manifest.csv` / `val_manifest.csv`",
        "- `split_summary.csv` / `split_check.md`",
        "- `training_config.yaml` / `training_log.csv` / `best_model.pth`",
        "- `confusion_matrix.png` / `val_predictions.csv` / `per_identity_metrics.csv` / `baseline_vs_model.csv`",
        "",
    ]
    (OUT / "evaluation_report.md").write_text("\n".join(lines), encoding="utf-8")

    print("\n=== FINAL ===")
    print(f"identities={num_classes} train={len(train_rows)} val={len(val_rows)} "
          f"tracks={train_tracks}/{val_tracks}")
    print(f"best_epoch={best['epoch']} model_rank1={model_metrics['rank1']:.4f} "
          f"model_mAP={model_metrics['map']:.4f}")
    print(f"baseline_rank1={base_metrics['rank1']:.4f} baseline_mAP={base_metrics['map']:.4f}")
    print(f"weights={OUT/'best_model.pth'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
