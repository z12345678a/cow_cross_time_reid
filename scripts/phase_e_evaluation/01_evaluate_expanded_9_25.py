#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""9_25_expanded 独立花纹检索基线验证（只读特征/图库/质量报告）。

目的：检验原 1-NN 闭环结果是否被同轨迹、相邻帧或重复样本泄漏。
输出：reports/gallery_quality/9_25_expanded/independent_eval/
    evaluation_summary.csv
    per_identity_results.csv
    confusion_matrix.csv
    retrieval_examples/
    evaluation_report.md

不训练、不重新提特征、不改身份标签、不改图库、不跑检测/OCR/分割/绑定。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

PROJECT = Path(__file__).resolve().parents[1]
GALLERY = PROJECT / "data/cow_visual_gallery/9_25_expanded"
FEATURES = PROJECT / "data/features/9_25_expanded/index/features.npz"
QUALITY = PROJECT / "reports/gallery_quality/9_25_expanded/gallery_quality_summary.csv"
OUT = PROJECT / "reports/gallery_quality/9_25_expanded/independent_eval"

EAR_IDS = ["0659", "0675", "0696", "0699", "0700", "0716", "0745",
           "0770", "0780", "0795", "0819", "0827", "0842", "0915", "1006"]
FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
]


def read_csv(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def font(size: int, bold: bool = False):
    for p in FONT_CANDIDATES:
        if Path(p).is_file() and (("Bold" in p) == bold):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    for p in FONT_CANDIDATES:
        if Path(p).is_file():
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


def load_samples():
    quality = {r["sample_id"]: r for r in read_csv(QUALITY)}
    d = np.load(FEATURES, allow_pickle=True)
    X = np.nan_to_num(np.asarray(d["X"], dtype=np.float32))
    ids = [str(x) for x in d["sample_ids"]]
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    unit = X / norms

    samples = []
    for ear in EAR_IDS:
        for r in read_csv(GALLERY / ear / "metadata.csv"):
            sid = r["sample_id"]
            if sid not in ids:
                continue
            i = ids.index(sid)
            q = quality.get(sid, {})
            try:
                frame = int(float(r["frame_idx"]))
            except (TypeError, ValueError):
                frame = -1
            samples.append({
                "sid": sid,
                "ear": ear,
                "track": r.get("track_id", ""),
                "frame": frame,
                "instance": r.get("instance_id", ""),
                "vec": unit[i],
                "complete": q.get("complete_sample") == "true",
                "high": q.get("high_quality") == "true",
                "dup": hashlib.md5(np.round(unit[i], 6).tobytes()).hexdigest(),
            })
    return samples


def cosine(a, b) -> float:
    return float(np.dot(a, b))


def subset(samples: list[dict], name: str) -> list[dict]:
    if name == "complete":
        return [s for s in samples if s["complete"]]
    if name == "high_quality":
        return [s for s in samples if s["high"]]
    return list(samples)


def closed_set_eval(items: list[dict]) -> dict:
    correct = 0
    confusions = Counter()
    same_track_nearest = 0
    adjacent_nearest = 0
    per_ear = defaultdict(lambda: {"queries": 0, "correct": 0, "incorrect": 0, "tracks": set()})
    for q in items:
        per_ear[q["ear"]]["queries"] += 1
        per_ear[q["ear"]]["tracks"].add(q["track"])
        sims = [(cosine(q["vec"], g["vec"]), g) for g in items if g["sid"] != q["sid"]]
        if not sims:
            continue
        _, best = max(sims, key=lambda x: x[0])
        if best["track"] == q["track"]:
            same_track_nearest += 1
        if abs(best["frame"] - q["frame"]) <= 25:
            adjacent_nearest += 1
        if best["ear"] == q["ear"]:
            correct += 1
            per_ear[q["ear"]]["correct"] += 1
        else:
            per_ear[q["ear"]]["incorrect"] += 1
            confusions[(q["ear"], best["ear"])] += 1
    n = len(items)
    return {
        "protocol": "closed_set_leave_one_out",
        "n_samples": n,
        "n_queries": n,
        "n_eligible": n,
        "n_correct": correct,
        "accuracy": correct / n if n else 0.0,
        "per_ear": per_ear,
        "confusions": confusions,
        "same_track_nearest_rate": same_track_nearest / n if n else 0.0,
        "adjacent_nearest_rate": adjacent_nearest / n if n else 0.0,
    }


def track_disjoint_eval(items: list[dict], adjacent_frames: int) -> dict:
    correct = 0
    eligible = 0
    confusions = Counter()
    per_ear = defaultdict(lambda: {
        "queries": 0, "eligible": 0, "correct": 0, "incorrect": 0,
        "tracks": set(), "ineligible": 0,
    })
    examples = []
    for q in items:
        per_ear[q["ear"]]["queries"] += 1
        per_ear[q["ear"]]["tracks"].add(q["track"])
        gallery = []
        for g in items:
            if g["sid"] == q["sid"]:
                continue
            if g["track"] == q["track"]:
                continue
            if abs(g["frame"] - q["frame"]) <= adjacent_frames:
                continue
            if g["dup"] == q["dup"]:
                continue
            gallery.append(g)
        same_ear = [g for g in gallery if g["ear"] == q["ear"]]
        if not same_ear:
            per_ear[q["ear"]]["ineligible"] += 1
            continue
        eligible += 1
        per_ear[q["ear"]]["eligible"] += 1
        scored = [(cosine(q["vec"], g["vec"]), g) for g in gallery]
        score, best = max(scored, key=lambda x: x[0])
        ok = best["ear"] == q["ear"]
        if ok:
            correct += 1
            per_ear[q["ear"]]["correct"] += 1
        else:
            per_ear[q["ear"]]["incorrect"] += 1
            confusions[(q["ear"], best["ear"])] += 1
        examples.append({
            "query": q, "top1": best, "score": score, "correct": ok,
        })
    return {
        "protocol": "track_disjoint_leave_one_track_out",
        "n_samples": len(items),
        "n_queries": len(items),
        "n_eligible": eligible,
        "n_correct": correct,
        "accuracy": correct / eligible if eligible else 0.0,
        "per_ear": per_ear,
        "confusions": confusions,
        "examples": examples,
        "same_track_nearest_rate": 0.0,
        "adjacent_nearest_rate": 0.0,
    }


def load_image(path: Path, mask: bool = False):
    if not path.is_file():
        return None
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        return None
    if mask:
        if img.ndim == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        img = (img > 127).astype(np.uint8) * 255
        return cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    if img.ndim == 3 and img.shape[2] == 4:
        alpha = img[:, :, 3:4].astype(np.float32) / 255.0
        img = img[:, :, :3].astype(np.float32) * alpha + 255.0 * (1 - alpha)
        img = img.astype(np.uint8)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def thumb(path: Path, size=(230, 165), mask=False):
    canvas = Image.new("RGB", size, (245, 245, 245))
    img = load_image(path, mask=mask)
    if img is None:
        d = ImageDraw.Draw(canvas)
        d.rectangle([0, 0, size[0] - 1, size[1] - 1], outline=(190, 40, 40), width=2)
        d.text((10, size[1] // 2 - 8), "MISSING", fill=(170, 20, 20), font=font(14, True))
        return canvas
    pil = Image.fromarray(img)
    pil.thumbnail(size, Image.LANCZOS)
    canvas.paste(pil, ((size[0] - pil.width) // 2, (size[1] - pil.height) // 2))
    return canvas


def make_example_image(ex: dict, out_path: Path) -> None:
    q, top1 = ex["query"], ex["top1"]
    tw, th = 230, 165
    pad = 12
    label = "CORRECT" if ex["correct"] else "WRONG"
    q_text = f"QUERY {q['sid']}  ear={q['ear']} track={q['track']} frame={q['frame']}"
    top_text = (f"TOP1 {top1['sid']}  ear={top1['ear']} track={top1['track']} "
                f"frame={top1['frame']}  cos={ex['score']:.4f}  {label}")
    text_font = font(13, True)
    probe = ImageDraw.Draw(Image.new("RGB", (10, 10)))
    base_w = tw * 3 + pad * 4
    width = max(base_w, int(probe.textlength(q_text, font=text_font)) + pad * 2,
                int(probe.textlength(top_text, font=text_font)) + pad * 2)
    height = th * 2 + 110
    canvas = Image.new("RGB", (width, height), "white")
    d = ImageDraw.Draw(canvas)
    d.text((pad, 8), q_text, fill=(20, 20, 20), font=text_font)
    row2_y = 24
    for i, name in enumerate(["original", "masked", "mask"]):
        x = pad + i * (tw + pad)
        if name == "original":
            p = GALLERY / q["ear"] / "original_crops" / f"{q['sid']}.jpg"
        elif name == "masked":
            p = GALLERY / q["ear"] / "masked_crops" / f"{q['sid']}.png"
        else:
            p = GALLERY / q["ear"] / "masks" / f"{q['sid']}.png"
        img = thumb(p, (tw, th), mask=(name == "mask"))
        canvas.paste(img, (x, row2_y + 18))
        d.text((x, row2_y), name, fill=(80, 80, 80), font=font(12))
    color = (24, 120, 60) if ex["correct"] else (180, 30, 30)
    d.text((pad, row2_y + th + 22), top_text, fill=color, font=text_font)
    row3_y = row2_y + th + 42
    for i, name in enumerate(["original", "masked", "mask"]):
        x = pad + i * (tw + pad)
        if name == "original":
            p = GALLERY / top1["ear"] / "original_crops" / f"{top1['sid']}.jpg"
        elif name == "masked":
            p = GALLERY / top1["ear"] / "masked_crops" / f"{top1['sid']}.png"
        else:
            p = GALLERY / top1["ear"] / "masks" / f"{top1['sid']}.png"
        img = thumb(p, (tw, th), mask=(name == "mask"))
        canvas.paste(img, (x, row3_y + 18))
        d.text((x, row3_y), name, fill=(80, 80, 80), font=font(12))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, quality=88)


def pick_examples(ev: dict, max_each: int):
    correct = [e for e in ev["examples"] if e["correct"]]
    wrong = [e for e in ev["examples"] if not e["correct"]]
    correct.sort(key=lambda e: e["score"], reverse=True)
    wrong.sort(key=lambda e: e["score"], reverse=True)
    return correct[:max_each] + wrong[:max_each]


def main() -> int:
    ap = argparse.ArgumentParser(description="9_25_expanded 独立花纹检索基线验证")
    ap.add_argument("--adjacent-frames", type=int, default=25,
                    help="检索时排除与查询帧相差不超过该值的图库样本（25fps 下 25 帧=1 秒）")
    ap.add_argument("--examples", type=int, default=6, help="每个设置最多导出的正确/错误示例数")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "retrieval_examples").mkdir(parents=True, exist_ok=True)

    samples = load_samples()
    subsets = {
        "complete": subset(samples, "complete"),
        "high_quality": subset(samples, "high_quality"),
    }

    results = {}
    for name, items in subsets.items():
        results[("closed_set", name)] = closed_set_eval(items)
        results[("track_disjoint", name)] = track_disjoint_eval(items, args.adjacent_frames)

    # evaluation_summary.csv
    summary_rows = []
    for (proto, name), ev in results.items():
        if proto == "track_disjoint":
            evaluated = sum(1 for e in ev["per_ear"].values() if e.get("eligible", 0) > 0)
        else:
            evaluated = len(ev["per_ear"])
        ineligible = len(EAR_IDS) - evaluated
        summary_rows.append({
            "setting": f"{proto}_{name}",
            "protocol": ev["protocol"],
            "subset": name,
            "n_samples": ev["n_samples"],
            "n_queries": ev["n_queries"],
            "n_eligible_queries": ev["n_eligible"],
            "n_correct": ev["n_correct"],
            "top1_accuracy": round(ev["accuracy"], 6),
            "n_identities_present": len(ev["per_ear"]),
            "n_identities_evaluated": evaluated,
            "n_identities_ineligible": ineligible,
            "adjacent_frame_threshold": args.adjacent_frames if proto == "track_disjoint" else "",
            "same_track_nearest_rate": round(ev["same_track_nearest_rate"], 6),
            "adjacent_nearest_rate": round(ev["adjacent_nearest_rate"], 6),
            "notes": ("原始闭环 LOO：图库含同轨迹/相邻帧，存在泄漏" if proto == "closed_set"
                      else "按 Track ID 留一轨迹；排除同轨迹、相邻帧、重复特征"),
        })
    write_csv(OUT / "evaluation_summary.csv", summary_rows,
              ["setting", "protocol", "subset", "n_samples", "n_queries", "n_eligible_queries",
               "n_correct", "top1_accuracy", "n_identities_present", "n_identities_evaluated",
               "n_identities_ineligible", "adjacent_frame_threshold", "same_track_nearest_rate",
               "adjacent_nearest_rate", "notes"])

    # per_identity_results.csv
    per_rows = []
    for (proto, name), ev in results.items():
        all_ears = set(EAR_IDS)
        for ear in sorted(all_ears):
            e = ev["per_ear"].get(ear)
            if e is None:
                per_rows.append({
                    "setting": f"{proto}_{name}", "ear_id": ear,
                    "total_samples": 0, "unique_tracks": 0, "queries": 0,
                    "eligible_queries": 0, "correct": 0, "incorrect": 0,
                    "accuracy": "", "eligible": "false", "reason": "no_samples",
                })
                continue
            tracks = e.get("tracks", set())
            eligible_q = e.get("eligible", e.get("queries", 0))
            reason = ""
            if proto == "track_disjoint":
                if eligible_q == 0:
                    reason = ("single_track" if len(tracks) < 2
                              else "no_same_ear_gallery_after_exclusions")
            per_rows.append({
                "setting": f"{proto}_{name}", "ear_id": ear,
                "total_samples": e.get("queries", 0),
                "unique_tracks": len(tracks) if isinstance(tracks, set) else "",
                "queries": e.get("queries", 0),
                "eligible_queries": eligible_q,
                "correct": e.get("correct", 0),
                "incorrect": e.get("incorrect", 0) if eligible_q else 0,
                "accuracy": round(e.get("correct", 0) / eligible_q, 6) if eligible_q else "",
                "eligible": str(eligible_q > 0).lower(),
                "reason": reason,
            })
    write_csv(OUT / "per_identity_results.csv", per_rows,
              ["setting", "ear_id", "total_samples", "unique_tracks", "queries",
               "eligible_queries", "correct", "incorrect", "accuracy", "eligible", "reason"])

    # confusion_matrix.csv
    conf_rows = []
    for (proto, name), ev in results.items():
        for (true_ear, pred_ear), count in sorted(ev["confusions"].items()):
            conf_rows.append({
                "setting": f"{proto}_{name}", "true_ear": true_ear,
                "pred_ear": pred_ear, "count": count,
            })
        for ear in EAR_IDS:
            e = ev["per_ear"].get(ear)
            if e is None:
                continue
            correct = e.get("correct", 0)
            if correct:
                conf_rows.append({
                    "setting": f"{proto}_{name}", "true_ear": ear,
                    "pred_ear": ear, "count": correct,
                })
    write_csv(OUT / "confusion_matrix.csv", conf_rows,
              ["setting", "true_ear", "pred_ear", "count"])

    # retrieval examples
    example_rows = []
    for proto, name in [("track_disjoint", "complete"), ("track_disjoint", "high_quality")]:
        ev = results[(proto, name)]
        picked = pick_examples(ev, args.examples)
        for idx, ex in enumerate(picked, 1):
            q, top1 = ex["query"], ex["top1"]
            tag = "correct" if ex["correct"] else "wrong"
            fname = f"{name}_{idx:02d}_{tag}_{q['sid']}__{top1['sid']}.jpg"
            out_path = OUT / "retrieval_examples" / fname
            make_example_image(ex, out_path)
            example_rows.append({
                "setting": f"{proto}_{name}",
                "query_sample_id": q["sid"], "query_ear": q["ear"],
                "query_track": q["track"], "query_frame": q["frame"],
                "top1_sample_id": top1["sid"], "top1_ear": top1["ear"],
                "top1_track": top1["track"], "top1_frame": top1["frame"],
                "cosine": round(ex["score"], 6),
                "correct": str(ex["correct"]).lower(),
                "image": f"retrieval_examples/{fname}",
            })
    write_csv(OUT / "retrieval_examples" / "examples.csv", example_rows,
              ["setting", "query_sample_id", "query_ear", "query_track", "query_frame",
               "top1_sample_id", "top1_ear", "top1_track", "top1_frame", "cosine",
               "correct", "image"])

    # report
    def acc(proto, name):
        return results[(proto, name)]["accuracy"]

    def n(proto, name):
        return results[(proto, name)]["n_eligible"]

    cc = results[("closed_set", "complete")]
    ch = results[("closed_set", "high_quality")]
    tc = results[("track_disjoint", "complete")]
    th = results[("track_disjoint", "high_quality")]

    lines = [
        "# 9_25_expanded 独立花纹检索基线验证",
        "",
        f"生成时间：{datetime.now().astimezone().isoformat(timespec='seconds')}",
        "",
        "## 1. 数据与协议",
        "",
        f"- 图库：`data/cow_visual_gallery/9_25_expanded/`（{len(samples)} 条有特征样本）",
        "- 特征：`data/features/9_25_expanded/index/features.npz`（107 维，余弦相似度）",
        "- 质量：`reports/gallery_quality/9_25_expanded/gallery_quality_summary.csv`",
        "- 原始基线：closed-set leave-one-out，查询样本与图库中其余所有样本比较。",
        f"- 独立评估：按 Track ID 留一轨迹（leave-one-track-out）；同一 Track 不同时进入图库和查询；"
        f"检索时排除同轨迹、帧差 ≤ {args.adjacent_frames} 的相邻帧、重复特征。",
        "",
        "## 2. 总体结果",
        "",
        "| 设置 | 协议 | 样本/查询 | 可评估查询 | Top-1 正确 | Top-1 准确率 |",
        "|---|---|---:|---:|---:|---:|",
        f"| 完整样本 | closed-set LOO（原基线） | {cc['n_queries']} | {cc['n_eligible']} | {cc['n_correct']} | {cc['accuracy']:.3f} |",
        f"| 高质量样本 | closed-set LOO（原基线） | {ch['n_queries']} | {ch['n_eligible']} | {ch['n_correct']} | {ch['accuracy']:.3f} |",
        f"| 完整样本 | Track-disjoint | {tc['n_queries']} | {tc['n_eligible']} | {tc['n_correct']} | {tc['accuracy']:.3f} |",
        f"| 高质量样本 | Track-disjoint | {th['n_queries']} | {th['n_eligible']} | {th['n_correct']} | {th['accuracy']:.3f} |",
        "",
        "## 3. 泄漏检查",
        "",
        f"- 原基线中，最近邻来自**同一轨迹**的比例：完整样本 {cc['same_track_nearest_rate']:.1%}，"
        f"高质量样本 {ch['same_track_nearest_rate']:.1%}。",
        f"- 原基线中，最近邻与查询帧差 ≤ {args.adjacent_frames} 帧（约 1 秒）的比例：完整样本 {cc['adjacent_nearest_rate']:.1%}，"
        f"高质量样本 {ch['adjacent_nearest_rate']:.1%}。",
        "- 说明原闭环 1-NN 的同轨迹/相邻帧样本直接参与了匹配，准确率被高估。",
        "- Track-disjoint 评估中同轨迹样本被强制排除，相邻帧与重复特征也被排除。",
        "",
        "## 4. 每个 Ear ID 的独立评估结果",
        "",
        "### 完整样本（Track-disjoint）",
        "",
        "| Ear ID | 样本 | Track 数 | 可评估查询 | 正确 | 错误 | 准确率 | 状态 |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for ear in EAR_IDS:
        e = tc["per_ear"].get(ear)
        if e is None:
            lines.append(f"| {ear} | 0 | 0 | 0 | 0 | 0 | — | no_samples |")
        else:
            tracks = len(e["tracks"])
            eq = e["eligible"]
            if eq:
                lines.append(f"| {ear} | {e['queries']} | {tracks} | {eq} | {e['correct']} | {e['incorrect']} | {e['correct']/eq:.3f} | OK |")
            else:
                lines.append(f"| {ear} | {e['queries']} | {tracks} | 0 | 0 | 0 | — | ineligible |")
    lines += [
        "",
        "### 高质量样本（Track-disjoint）",
        "",
        "| Ear ID | 样本 | Track 数 | 可评估查询 | 正确 | 错误 | 准确率 | 状态 |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for ear in EAR_IDS:
        e = th["per_ear"].get(ear)
        if e is None:
            lines.append(f"| {ear} | 0 | 0 | 0 | 0 | 0 | — | no_samples |")
        else:
            tracks = len(e["tracks"])
            eq = e["eligible"]
            if eq:
                lines.append(f"| {ear} | {e['queries']} | {tracks} | {eq} | {e['correct']} | {e['incorrect']} | {e['correct']/eq:.3f} | OK |")
            else:
                lines.append(f"| {ear} | {e['queries']} | {tracks} | 0 | 0 | 0 | — | ineligible |")

    lines += ["", "## 5. 主要混淆身份（Track-disjoint）", ""]
    for proto, name, ev in [("track_disjoint", "complete", tc), ("track_disjoint", "high_quality", th)]:
        top = sorted(ev["confusions"].items(), key=lambda x: -x[1])[:8]
        lines.append(f"### {name}")
        if not top:
            lines.append("- 无错误混淆")
        else:
            for (t, p), c in top:
                lines.append(f"- {t} → {p}: {c}")
        lines.append("")

    ineligible_c = [ear for ear in EAR_IDS if tc["per_ear"].get(ear) is None or tc["per_ear"][ear]["eligible"] == 0]
    ineligible_h = [ear for ear in EAR_IDS if th["per_ear"].get(ear) is None or th["per_ear"][ear]["eligible"] == 0]
    lines += [
        "## 6. 不满足独立评估条件的身份",
        "",
        f"- 完整样本：{', '.join(ineligible_c) if ineligible_c else '无'}",
        f"- 高质量样本：{', '.join(ineligible_h) if ineligible_h else '无'}",
        "- 主要原因：该子集中只有 1 个 Track（无法形成同身份图库），或没有高质量样本。",
        "",
        "## 7. 结论",
        "",
        "- 原闭环 1-NN 存在同轨迹/相邻帧泄漏，不能作为独立泛化指标。",
        "- Track-disjoint 结果才是更可信的花纹检索基线；完整样本和高质量样本分别报告。",
        "- 若 Track-disjoint 准确率明显低于闭环，说明花纹特征对同一 Track 的依赖较强，"
        "需要跨 Track/跨日期数据才能训练稳健的花纹 ReID。",
        "- 本次未训练模型、未重新提特征、未修改身份标签或原始图库。",
        "",
        "## 8. 产物",
        "",
        "- `evaluation_summary.csv`",
        "- `per_identity_results.csv`",
        "- `confusion_matrix.csv`",
        "- `retrieval_examples/`（含 `examples.csv`）",
        "- `evaluation_report.md`",
    ]
    (OUT / "evaluation_report.md").write_text("\n".join(lines), encoding="utf-8")

    print(f"closed_set complete acc={cc['accuracy']:.4f} high={ch['accuracy']:.4f}")
    print(f"track_disjoint complete acc={tc['accuracy']:.4f} ({tc['n_correct']}/{tc['n_eligible']}) "
          f"high={th['accuracy']:.4f} ({th['n_correct']}/{th['n_eligible']})")
    print(f"same_track_nearest complete={cc['same_track_nearest_rate']:.3f} high={ch['same_track_nearest_rate']:.3f}")
    print(f"out={OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
