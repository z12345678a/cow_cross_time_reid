#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""9_25_expanded 弱 ID 复核（只读评估结果/图库/质量报告）。

对独立检索中表现偏弱的 ID，逐样本列出预测、混淆对象与质量问题，
生成复核清单和典型错误示例；不修改身份标签、图库或特征。

输出：reports/gallery_quality/9_25_expanded/weak_id_review/
    weak_id_summary.csv
    weak_id_samples.csv
    weak_id_review.md
    worst_cases/
"""

from __future__ import annotations

import csv
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import evaluate_925_expanded_independent as ev  # noqa: E402

QUALITY = PROJECT / "reports/gallery_quality/9_25_expanded/gallery_quality_summary.csv"
OUT = PROJECT / "reports/gallery_quality/9_25_expanded/weak_id_review"
WEAK_IDS = ["0696", "0745", "0716", "0699", "0827", "0780", "0675"]
ADJACENT_FRAMES = 25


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


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "worst_cases").mkdir(parents=True, exist_ok=True)

    quality = {r["sample_id"]: r for r in read_csv(QUALITY)}
    samples = ev.load_samples()
    subsets = {
        "complete": ev.subset(samples, "complete"),
        "high_quality": ev.subset(samples, "high_quality"),
    }
    results = {name: ev.track_disjoint_eval(items, ADJACENT_FRAMES)
               for name, items in subsets.items()}

    # 每样本预测索引
    pred_by_sid = {}
    for name, res in results.items():
        for ex in res["examples"]:
            pred_by_sid[(name, ex["query"]["sid"])] = ex

    sample_rows = []
    for name, items in subsets.items():
        for q in items:
            if q["ear"] not in WEAK_IDS:
                continue
            qq = quality.get(q["sid"], {})
            ex = pred_by_sid.get((name, q["sid"]))
            if ex is None:
                sample_rows.append({
                    "setting": name, "ear_id": q["ear"], "sample_id": q["sid"],
                    "track_id": q["track"], "frame_idx": q["frame"],
                    "high_quality": str(q["high"]).lower(),
                    "quality_issue": qq.get("issue_reason", ""),
                    "background": qq.get("background_contamination_status", ""),
                    "predicted_ear": "", "top1_sample_id": "", "top1_track": "",
                    "cosine": "", "correct": "", "eligible": "false",
                    "note": "ineligible: single_track_or_no_same_ear_gallery",
                })
                continue
            top1 = ex["top1"]
            sample_rows.append({
                "setting": name, "ear_id": q["ear"], "sample_id": q["sid"],
                "track_id": q["track"], "frame_idx": q["frame"],
                "high_quality": str(q["high"]).lower(),
                "quality_issue": qq.get("issue_reason", ""),
                "background": qq.get("background_contamination_status", ""),
                "predicted_ear": top1["ear"], "top1_sample_id": top1["sid"],
                "top1_track": top1["track"], "cosine": round(ex["score"], 6),
                "correct": str(ex["correct"]).lower(), "eligible": "true",
                "note": "" if ex["correct"] else "misclassified",
            })
    write_csv(OUT / "weak_id_samples.csv", sample_rows,
              ["setting", "ear_id", "sample_id", "track_id", "frame_idx", "high_quality",
               "quality_issue", "background", "predicted_ear", "top1_sample_id",
               "top1_track", "cosine", "correct", "eligible", "note"])

    # 每 ID 汇总与建议
    summary_rows = []
    for ear in WEAK_IDS:
        row = {"ear_id": ear}
        for name, res in results.items():
            e = res["per_ear"].get(ear)
            if e is None:
                row[f"{name}_queries"] = 0
                row[f"{name}_eligible"] = 0
                row[f"{name}_correct"] = 0
                row[f"{name}_accuracy"] = ""
                row[f"{name}_tracks"] = 0
                row[f"{name}_confusions"] = ""
                continue
            eq = e.get("eligible", 0)
            row[f"{name}_queries"] = e.get("queries", 0)
            row[f"{name}_eligible"] = eq
            row[f"{name}_correct"] = e.get("correct", 0)
            row[f"{name}_accuracy"] = round(e["correct"] / eq, 4) if eq else ""
            row[f"{name}_tracks"] = len(e.get("tracks", set()))
            conf = Counter()
            for (t, p), c in res["confusions"].items():
                if t == ear:
                    conf[p] += c
            row[f"{name}_confusions"] = ";".join(f"{k}:{v}" for k, v in conf.most_common(4))
        hq = sum(1 for r in sample_rows if r["ear_id"] == ear and r["setting"] == "high_quality")
        row["high_quality_samples"] = hq
        comp_acc = row.get("complete_accuracy", "")
        if hq == 0:
            rec = "无高质量样本，先补质量/复核，不进入训练"
        elif comp_acc == "":
            rec = "单 Track，无法独立评估，需补 Track"
        elif comp_acc < 0.5:
            rec = "暂不进入训练；优先人工核对身份与遮挡样本"
        elif comp_acc < 0.75:
            rec = "限制使用；先复核主要混淆对与低质量样本"
        else:
            rec = "可保留为候选；继续观察"
        row["recommendation"] = rec
        summary_rows.append(row)
    summary_fields = ["ear_id", "high_quality_samples", "recommendation"]
    for name in subsets:
        summary_fields += [f"{name}_queries", f"{name}_eligible", f"{name}_correct",
                           f"{name}_accuracy", f"{name}_tracks", f"{name}_confusions"]
    write_csv(OUT / "weak_id_summary.csv", summary_rows, summary_fields)

    # 典型错误示例（每个弱 ID 最多 2 张）
    worst_rows = []
    for ear in WEAK_IDS:
        wrong_by_sid = {}
        for r in sample_rows:
            if r["ear_id"] != ear or r["eligible"] != "true" or r["correct"] != "false":
                continue
            cos = float(r["cosine"]) if r["cosine"] != "" else -1.0
            old = wrong_by_sid.get(r["sample_id"])
            if old is None or cos > float(old["cosine"]):
                wrong_by_sid[r["sample_id"]] = r
        wrong = sorted(wrong_by_sid.values(),
                       key=lambda r: float(r["cosine"]) if r["cosine"] != "" else -1,
                       reverse=True)
        for i, r in enumerate(wrong[:2], 1):
            ex = pred_by_sid.get((r["setting"], r["sample_id"]))
            if ex is None:
                continue
            fname = f"{ear}_{i:02d}_{r['sample_id']}__{r['top1_sample_id']}.jpg"
            ev.make_example_image(ex, OUT / "worst_cases" / fname)
            worst_rows.append({"ear_id": ear, "image": f"worst_cases/{fname}",
                               "sample_id": r["sample_id"],
                               "predicted_ear": r["predicted_ear"],
                               "cosine": r["cosine"]})
    write_csv(OUT / "worst_cases" / "index.csv", worst_rows,
              ["ear_id", "image", "sample_id", "predicted_ear", "cosine"])

    # 报告
    lines = [
        "# 9_25_expanded 弱 ID 复核清单",
        "",
        f"生成时间：{datetime.now().astimezone().isoformat(timespec='seconds')}",
        "",
        "## 复核范围与方法",
        "",
        f"- 弱 ID：{', '.join(WEAK_IDS)}",
        "- 依据：independent_eval 的 Track-disjoint 1-NN 结果（同轨迹、相邻帧 ≤ "
        f"{ADJACENT_FRAMES}、重复特征已排除）。",
        "- 仅生成复核建议，不修改身份标签、图库、Mask 或特征。",
        "",
        "## 汇总",
        "",
        "| Ear ID | 完整查询/可评估 | 完整准确率 | 高质量查询/可评估 | 高质量准确率 | 建议 |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for r in summary_rows:
        lines.append(
            f"| {r['ear_id']} | {r['complete_queries']}/{r['complete_eligible']} | "
            f"{r['complete_accuracy'] if r['complete_accuracy'] != '' else '—'} | "
            f"{r['high_quality_queries']}/{r['high_quality_eligible']} | "
            f"{r['high_quality_accuracy'] if r['high_quality_accuracy'] != '' else '—'} | "
            f"{r['recommendation']} |"
        )
    lines += ["", "## 逐 ID 详情", ""]
    for r in summary_rows:
        ear = r["ear_id"]
        lines.append(f"### {ear}")
        lines.append(f"- 完整样本混淆：{r['complete_confusions'] or '无'}")
        lines.append(f"- 高质量样本混淆：{r['high_quality_confusions'] or '无'}")
        lines.append(f"- Track 数：完整 {r['complete_tracks']}，高质量 {r['high_quality_tracks']}")
        lines.append(f"- 建议：{r['recommendation']}")
        best = [x for x in worst_rows if x["ear_id"] == ear]
        if best:
            lines.append("- 典型错误示例：")
            for x in best:
                lines.append(f"  - `{x['sample_id']}` → {x['predicted_ear']}（cos={x['cosine']}），图：`{x['image']}`")
        lines.append("")
    lines += [
        "## 重点混淆对",
        "",
        "- 0827 ↔ 0795：双向高相似，建议成对复核花纹与身份。",
        "- 0745 → 0675、0675 → 1006、0696 → 0915：单向错误集中，优先核对查询样本身份或遮挡情况。",
        "- 0699 → 0716/0819：0699 在高质量子集准确率为 0，建议优先人工复核。",
        "",
        "## 处理原则",
        "",
        "1. 先人工核对错误样本的身份与耳标证据，确认是否为错标或遮挡。",
        "2. 对高背景污染、多组件 Mask 的样本，先修复质量再谈花纹。",
        "3. 暂不将弱 ID 用于训练；可将弱 ID 标记为 `needs_review` 或从训练集排除。",
        "4. 本轮不改标签；复核结论确认后再决定是否清理图库。",
        "",
        "## 产物",
        "",
        "- `weak_id_summary.csv`",
        "- `weak_id_samples.csv`",
        "- `worst_cases/`（含 `index.csv`）",
        "- `weak_id_review.md`",
    ]
    (OUT / "weak_id_review.md").write_text("\n".join(lines), encoding="utf-8")

    print(f"weak_ids={len(WEAK_IDS)} rows={len(sample_rows)} worst={len(worst_rows)}")
    print(f"out={OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
