#!/usr/bin/env python3
"""校验阶段3分割审核结果，并导出“裁剪正确”的牛体图清单。

输入：
  ear_id_candidates/identity_review/decisions/cow_seg_review_decisions.csv（人工审核导出）
  ear_id_candidates/identity_review/decisions/ear_tag_review_*_decisions.csv（耳标审核，定义日期级身份范围）
  outputs/stage3_seg_review/instances.csv（自动生成）
输出：
  outputs/stage3_seg_review/decisions/seg_review_summary.md
  outputs/stage3_seg_review/selected_cow_crops.csv
"""
from __future__ import annotations

import argparse
import csv
import sys
import traceback
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import importlib.util as _ilu  # noqa: E402

_GUARD_SPEC = _ilu.spec_from_file_location(
    "run_guard_v2",
    Path(__file__).resolve().parent.parent / "phase_d_features" / "04_run_guard_v2.py",
)
run_guard = _ilu.module_from_spec(_GUARD_SPEC)  # type: ignore[arg-type]
_GUARD_SPEC.loader.exec_module(run_guard)  # type: ignore[union-attr]

WORKSPACE = Path("/data1/cow_multiview_new")
EAR = WORKSPACE / "cow_ear_tag_detection"
PROJECT = WORKSPACE / "cow_cross_time_reid"
import os as _os

STAGE3 = Path(_os.environ.get("STAGE3_DIR", str(PROJECT / "outputs/stage3_seg_review")))
DEC_CSV = Path(_os.environ.get(
    "SEG_DEC_CSV",
    str(EAR / "ear_id_candidates/identity_review/decisions/cow_seg_review_decisions.csv"),
))
_EAR_DEC_DIR = EAR / "ear_id_candidates/identity_review/decisions"
_DATE_TAG = _os.environ.get("SEG_REVIEW_DATE_TAG", "").strip()  # 如 927
EAR_DECISIONS = (sorted(_EAR_DEC_DIR.glob(f"ear_tag_review_{_DATE_TAG}_decisions.csv"))
                 if _DATE_TAG
                 else sorted(_EAR_DEC_DIR.glob("ear_tag_review_*_decisions.csv")))
INST_CSV = STAGE3 / "instances.csv"
SUMMARY = STAGE3 / "decisions/seg_review_summary.md"
SELECTED = STAGE3 / "selected_cow_crops.csv"
OFFICIAL_SUMMARY = SUMMARY
OFFICIAL_SELECTED = SELECTED
DEFAULT_RUN_ROOT = PROJECT / "outputs/runs/validate_seg_review_decisions"
OUTPUT_FILES = ["seg_review_summary.md", "selected_cow_crops.csv"]

INPUT_SPECS = [
    (DEC_CSV, "seg_review_decisions"),
    (INST_CSV, "stage3_instances"),
    (EAR / "ear_id_candidates/identity_review/decisions", "ear_tag_decisions_dir"),
]

VALID = {"ok", "interference", "seg_bad", "pattern_blur", "discard"}


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def main() -> None:
    if not DEC_CSV.is_file():
        raise SystemExit(f"未找到审核文件：{DEC_CSV}")
    decisions = read_csv(DEC_CSV)
    instances = read_csv(INST_CSV)

    inst = {(r["date"], r["ear_id"], r["track_id"], r["frame_idx"]): r for r in instances}
    reviewed = {(r["date"], r["ear_id"], r["track_id"], r["frame_idx"]): r for r in decisions}

    errors: list[str] = []
    counts = Counter()
    for key, r in reviewed.items():
        d = r["decision"].strip()
        if d and d not in VALID:
            errors.append(f"{key} 非法决策 {d}")
        counts[d or "unreviewed"] += 1
        if key not in inst:
            errors.append(f"{key} 不在 instances.csv 中")

    missing = sorted(set(inst) - set(reviewed))
    if missing:
        errors.append(f"未出现在审核文件中的帧 {len(missing)} 条")

    unknown = sorted(set(reviewed) - set(inst))
    if len(decisions) != len(instances):
        errors.append(f"行数不一致：审核 {len(decisions)} / 实例 {len(instances)}")

    # 身份观察范围：按耳标审核的最终编号 + 日期，避免跨日期同号合并；
    # 同时并入分割实例/审核记录中出现的观察，防止漏计。
    observation_keys = {(r["date"], r["ear_id"]) for r in instances}
    observation_keys |= {(r["date"], r["ear_id"]) for r in decisions}
    for dec_path in EAR_DECISIONS:
        for r in read_csv(dec_path):
            if r["decision"].strip() in {"confirmed", "corrected"} and r["final_ear_id"].strip():
                observation_keys.add((r["date"], r["final_ear_id"].strip()))

    by_id = {key: Counter() for key in sorted(observation_keys)}
    for r in instances:
        by_id[(r["date"], r["ear_id"])]["unreviewed"] += 1
    for key, r in reviewed.items():
        d = r["decision"].strip()
        bucket = by_id[(r["date"], r["ear_id"])]
        if key in inst and bucket["unreviewed"] > 0:
            bucket["unreviewed"] -= 1
        bucket[d or "unreviewed"] += 1

    selected_rows = []
    for key, r in reviewed.items():
        d = r["decision"].strip()
        base = inst.get(key)
        if not base or d not in {"ok", "seg_bad"}:
            continue
        folder = STAGE3 / r["date"] / r["ear_id"] / f"{base['track_dir']}_f{r['frame_idx']}"
        selected_rows.append({
            "date": r["date"],
            "ear_id": r["ear_id"],
            "track_id": r["track_id"],
            "frame_idx": r["frame_idx"],
            "quality_tier": "A" if d == "ok" else "B",
            "usable_for_mask": 1 if d == "ok" else 0,
            "crop_path": str(folder / "cow_crop.jpg"),
            "masked_white_path": str(folder / "cow_masked_white.jpg"),
            "mask_path": str(folder / "target_mask.jpg"),
            "overlay_path": str(folder / "full_overlay.jpg"),
            "assoc_method": base["assoc_method"],
            "instance_conf": base["instance_conf"],
            "mask_ratio": base["mask_ratio"],
            "note": r.get("note", ""),
        })

    SELECTED.parent.mkdir(parents=True, exist_ok=True)
    with SELECTED.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(selected_rows[0].keys()) if selected_rows else [
            "date", "ear_id", "track_id", "frame_idx", "quality_tier", "usable_for_mask",
            "crop_path", "masked_white_path", "mask_path", "overlay_path",
            "assoc_method", "instance_conf", "mask_ratio", "note"])
        writer.writeheader()
        writer.writerows(selected_rows)

    lines = [
        "# 阶段3 分割审核校验汇总",
        "",
        f"- 审核文件：`{DEC_CSV}`",
        f"- 帧数：审核 {len(decisions)} / 实例 {len(instances)}",
        f"- 决策分布：" + " · ".join(f"{k} {v}" for k, v in counts.most_common()),
        f"- 校验问题：{len(errors)}",
        "",
        "## 校验结果",
        "",
    ]
    lines += [f"- {e}" for e in errors] if errors else ["- 无结构性问题"]
    lines += [
        "",
        "## 按日期+身份统计",
        "",
        "| 日期 | Ear ID | A 裁剪正确 | B 分割不完整 | 有干扰 | 丢弃 | 可用合计 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for date, ear_id in sorted(by_id):
        c = by_id[(date, ear_id)]
        lines.append(f"| {date} | {ear_id} | {c['ok']} | {c['seg_bad']} | {c['interference']} | {c['discard']} | {c['ok'] + c['seg_bad']} |")

    zero = [f"{d}:{e}" for d, e in sorted(by_id) if by_id[(d, e)]["ok"] + by_id[(d, e)]["seg_bad"] == 0]
    zero_by_date = Counter(z.split(":")[0] for z in zero)
    nearest = [r for r in selected_rows if r["assoc_method"] == "nearest"]
    lines += [
        "",
        "## 说明",
        "",
        f"- 可用牛体图：{len(selected_rows)} 张（A 级 {counts['ok']} + B 级 {counts['seg_bad']}）。",
        "- A 级可直接使用原图与白底 Mask；B 级建议只用原图裁剪，Mask 不可靠。",
        f"- 审核后 0 张可用的身份观察：{', '.join(zero) if zero else '无'}"
        f"（{' / '.join(f'{d} {n} 个' for d, n in sorted(zero_by_date.items())) or '无'}，共 {len(zero)} 个）。",
        f"- 最近邻关联（nearest）仍判可用：{len(nearest)} 张，建议抽查。",
        "- 有干扰、丢弃不进入图库；丢弃表示编号与牛体错配，属于错误身份。",
        "- 本脚本只读审核结果，不移动或删除任何图片。",
        "",
    ]
    SUMMARY.write_text("\n".join(lines), encoding="utf-8")

    print("决策分布：", dict(counts))
    print(f"错误 {len(errors)}，未审帧 {len(missing)}，未知帧 {len(unknown)}")
    print(f"裁剪正确 {len(selected_rows)} 张")
    print(f"汇总：{SUMMARY}")
    print(f"清单：{SELECTED}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="校验阶段3分割审核结果（带运行隔离与可追溯元数据）")
    parser.add_argument("--out-dir", help="输出目录；必须不存在，存在则拒绝覆盖")
    parser.add_argument("--run-root", help="未指定 --out-dir 时的运行根目录")
    parser.add_argument("--profile", choices=["temp", "formal"], default="temp", help="temp=临时测试，formal=正式候选")
    parser.add_argument("--baseline-metadata", help="上一轮 run_metadata.json，用于输入哈希比较")
    parser.add_argument("--dry-run", action="store_true", help="只记录输入与元数据，不执行校验")
    args = parser.parse_args()

    run = run_guard.Run(
        script_name="validate_seg_review_decisions.py",
        script_path=Path(__file__),
        run_root=Path(args.run_root) if args.run_root else DEFAULT_RUN_ROOT,
        out_dir=args.out_dir,
        profile=args.profile,
        baseline_metadata=args.baseline_metadata,
        official_outputs=[str(OFFICIAL_SUMMARY), str(OFFICIAL_SELECTED)],
    )
    SUMMARY = run.run_dir / "seg_review_summary.md"
    SELECTED = run.run_dir / "selected_cow_crops.csv"
    try:
        run.collect_inputs(INPUT_SPECS)
        if args.dry_run:
            run.finish("dry_run")
            run.print_summary()
        else:
            main()
            run.record_outputs([SUMMARY, SELECTED])
            run.finish("success")
            run.print_summary()
    except BaseException as exc:
        run.finish("failed", error=f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}")
        raise
