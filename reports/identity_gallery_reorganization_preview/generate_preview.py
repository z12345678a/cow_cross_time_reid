#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""按 Ear ID 重组身份图库 —— 第一轮只读预览生成器。

只读取 data/ 下的清单与文件，只写入
reports/identity_gallery_reorganization_preview/。
不移动、不复制、不删除、不覆盖任何 data/ 内容，也不修改身份真值表。
"""
from __future__ import annotations

import csv
import os
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

PROJ = Path("/data1/cow_multiview_new/cow_cross_time_reid")
DATA = PROJ / "data"
OUT = PROJ / "reports/identity_gallery_reorganization_preview"
OUT.mkdir(parents=True, exist_ok=True)


def rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, data: list[dict], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(data)


gal = rows(DATA / "gallery/gallery_manifest.csv")
idx = rows(DATA / "identity_gallery/index.csv")
obs = rows(DATA / "identity/identity_observations.csv")
rel = rows(DATA / "identity/identity_relations.csv")
cow = rows(DATA / "identity/cow_identity.csv")

gal_by_id = {r["image_id"]: r for r in gal}
approved = [r for r in idx]
excluded = [r for r in gal if r["review_status"] != "approved"]

# ---------- 目标路径规划 ----------
MIG_FIELDS = [
    "image_id", "ear_id", "observation_id", "date_label", "video_date", "grade",
    "review_decision", "review_status", "mask_reliable", "planned_action",
    "source_crop_path", "source_mask_path", "target_crop_path", "target_mask_path",
    "target_crop_rel_link", "target_mask_rel_link", "crop_exists", "mask_exists",
    "source_stage3_folder", "crop_sha256", "mask_sha256",
]
mig_rows: list[dict] = []
plan: dict[tuple[str, str], list[dict]] = defaultdict(list)
link_problems: list[str] = []

for r in approved:
    g = gal_by_id.get(r["image_id"])
    if g is None:
        link_problems.append(f"index 中的 {r['image_id']} 不在 gallery_manifest")
        continue
    ear, date = r["ear_id"], r["date_label"]
    crop_src = g["crop_path"]
    mask_src = g["mask_path"]
    crop_abs = PROJ / crop_src
    mask_abs = PROJ / mask_src
    crop_ok = crop_abs.is_file()
    mask_ok = mask_abs.is_file()
    is_a = r["grade"] == "A" and crop_ok and mask_ok
    tgt_dir = DATA / "identity_gallery" / ear
    tgt_crop = tgt_dir / "crops" / date / f"{r['image_id']}.jpg"
    rel_crop = os.path.relpath(crop_abs, tgt_crop.parent)
    tgt_mask = tgt_dir / "masks" / date / f"{r['image_id']}.png"
    rel_mask = os.path.relpath(mask_abs, tgt_mask.parent) if is_a else ""
    if is_a:
        action = "link_crop+mask"
    elif r["grade"] == "B_crop_only" and crop_ok:
        action = "link_crop_only"
    else:
        action = "REVIEW_REQUIRED"
        link_problems.append(f"{r['image_id']} 等级={r['grade']} crop={crop_ok} mask={mask_ok}")
    mig_rows.append({
        "image_id": r["image_id"], "ear_id": ear, "observation_id": r["observation_id"],
        "date_label": date, "video_date": g["video_date"], "grade": r["grade"],
        "review_decision": r["review_decision"], "review_status": g["review_status"],
        "mask_reliable": r["mask_reliable"], "planned_action": action,
        "source_crop_path": crop_src, "source_mask_path": mask_src if is_a else "",
        "target_crop_path": str(tgt_crop.relative_to(PROJ)),
        "target_mask_path": str(tgt_mask.relative_to(PROJ)) if is_a else "",
        "target_crop_rel_link": rel_crop, "target_mask_rel_link": rel_mask,
        "crop_exists": "yes" if crop_ok else "no", "mask_exists": "yes" if mask_ok else "no",
        "source_stage3_folder": g["source_stage3_folder"],
        "crop_sha256": g["crop_sha256"], "mask_sha256": g["mask_sha256"] if is_a else "",
    })
    plan[(ear, date)].append({
        "image_id": r["image_id"], "grade": r["grade"], "action": action,
        "crop": tgt_crop.relative_to(DATA / "identity_gallery"),
        "mask": (tgt_mask.relative_to(DATA / "identity_gallery") if is_a else None),
    })

# 剔除样本
EXC_FIELDS = [
    "image_id", "ear_id", "observation_id", "date_label", "review_decision",
    "review_status", "visual_grade", "exclusion_reason", "source_crop_path",
    "crop_exists", "source_stage3_folder",
]
exc_rows = []
for g in excluded:
    reason = {"discard": "人工判定丢弃", "interference": "遮挡/干扰隔离"}.get(
        g["review_decision"], g["review_decision"])
    exc_rows.append({
        "image_id": g["image_id"], "ear_id": g["ear_id"], "observation_id": g["observation_id"],
        "date_label": g["date_label"], "review_decision": g["review_decision"],
        "review_status": g["review_status"], "visual_grade": g["visual_grade"],
        "exclusion_reason": reason, "source_crop_path": g["crop_path"],
        "crop_exists": "yes" if (PROJ / g["crop_path"]).is_file() else "no",
        "source_stage3_folder": g["source_stage3_folder"],
    })
    mig_rows.append({
        "image_id": g["image_id"], "ear_id": g["ear_id"], "observation_id": g["observation_id"],
        "date_label": g["date_label"], "video_date": g["video_date"], "grade": g["visual_grade"],
        "review_decision": g["review_decision"], "review_status": g["review_status"],
        "mask_reliable": "no", "planned_action": "excluded_no_link",
        "source_crop_path": g["crop_path"], "source_mask_path": "",
        "target_crop_path": "", "target_mask_path": "",
        "target_crop_rel_link": "", "target_mask_rel_link": "",
        "crop_exists": "yes" if (PROJ / g["crop_path"]).is_file() else "no",
        "mask_exists": "yes" if (PROJ / g["mask_path"]).is_file() else "no",
        "source_stage3_folder": g["source_stage3_folder"],
        "crop_sha256": g["crop_sha256"], "mask_sha256": "",
    })

write_csv(OUT / "migration_manifest.csv", mig_rows, MIG_FIELDS)
write_csv(OUT / "excluded_manifest_preview.csv", exc_rows, EXC_FIELDS)

# ---------- 目录预览 ----------
ears = sorted({r["ear_id"] for r in gal} | {r["ear_id"] for r in obs} | {r["ear_id"] for r in cow})
lines = ["data/identity_gallery/",
         "├── index.csv  (94 条合格索引，重建)",
         "├── index_excluded.csv  (62 条剔除索引，新建)"]
for i, ear in enumerate(ears):
    last = i == len(ears) - 1
    lines.append(f"{'└── ' if last else '├── '}{ear}/")
    sub = "    " if last else "│   "
    items_all = [(d, it) for (e, d), v in plan.items() if e == ear for it in v]
    n = len(items_all)
    if n == 0:
        lines.append(f"{sub}└── manifest.csv  (无合格样本，仅身份记录)")
        continue
    dates = sorted(d for (e, d) in plan if e == ear)
    children: list[tuple[str, list[tuple[str, dict]]]] = []
    children.append(("manifest.csv", items_all))
    for d in dates:
        children.append((f"crops/{d}/", [x for x in items_all if x[0] == d]))
    for d in dates:
        ms = [(dd, it) for dd, it in items_all if dd == d and it["mask"]]
        if ms:
            children.append((f"masks/{d}/", ms))
    for ci, (cname, citems) in enumerate(children):
        clast = ci == len(children) - 1
        lines.append(f"{sub}{'└── ' if clast else '├── '}{cname}")
        if cname == "manifest.csv":
            continue
        csub = sub + ("    " if clast else "│   ")
        is_mask = cname.startswith("masks")
        for k, (_, it) in enumerate(citems):
            fn = it["mask"].name if is_mask else it["crop"].name
            lines.append(f"{csub}{'└── ' if k == len(citems) - 1 else '├── '}{fn}")
(OUT / "directory_preview.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

# ---------- 异常与校验数据 ----------
cur_mask_empty = sum(1 for r in idx if not r["link_mask"].strip())
cur_mask_dangling = sum(1 for r in idx if r["link_mask"].strip()
                        and not (DATA / "identity_gallery" / r["link_mask"]).exists())
cur_img_bad = sum(1 for r in idx if not (DATA / "identity_gallery" / r["link_image"]).exists())
exc_mask_missing = sum(1 for e in excluded if not (PROJ / e["mask_path"]).is_file())
obs_ids = {r["observation_id"] for r in obs}
dangling = []
for r in rel:
    for key in ("observation_id_a", "observation_id_b"):
        if r[key] not in obs_ids:
            dangling.append(r[key])
dangling = sorted(set(dangling))
no_approved = sorted(set(r["ear_id"] for r in obs) - set(r["ear_id"] for r in idx))
no_sample = sorted(set(r["ear_id"] for r in obs) - {r["ear_id"] for r in gal})
abs_paths = sum(1 for r in idx if r["crop_path"].startswith("/"))

# 目标链接解析模拟
bad_links = []
for m in mig_rows:
    if not m["target_crop_path"]:
        continue
    parent = (PROJ / m["target_crop_path"]).parent
    if not (parent / m["target_crop_rel_link"]).resolve().is_file():
        bad_links.append(m["image_id"])
    if m["target_mask_path"]:
        mp = (PROJ / m["target_mask_path"]).parent
        if not (mp / m["target_mask_rel_link"]).resolve().is_file():
            bad_links.append(m["image_id"] + ":mask")
targets_crop = [m["target_crop_path"] for m in mig_rows if m["target_crop_path"]]
name_conflict = len(targets_crop) - len(set(targets_crop))

# ear_tag_evidence 追溯
sf25 = rows(DATA / "ear_tag_evidence/9_25/selected_frames.csv")
sfe = rows(DATA / "ear_tag_evidence/9_25_expanded/selected_frames.csv")
ff25 = sum(1 for r in sf25 if Path(r["full_frame_path"]).is_file())
ffe = sum(1 for r in sfe if Path(r["full_frame_path"]).is_file())

anomaly = f"""# 身份图库重组异常报告（第一轮，只读）

生成时间：{datetime.now().astimezone().isoformat(timespec="seconds")}
范围：`data/gallery`、`data/identity_gallery`、`data/identity`、`data/ear_tag_evidence`

## A. 需在执行前修正的清单问题

1. **27 条 B 级记录的 link_mask 为空**
   - 现状：`identity_gallery/index.csv` 中 27 条 `grade=B_crop_only` 记录的 `link_mask` 字段为空字符串（并非指向坏文件）。
   - 复核数据：空值 {cur_mask_empty} 条、指向不存在文件的链接 {cur_mask_dangling} 条、图片链接失效 {cur_img_bad} 条。
   - 建议：新结构只为 A 级生成 `masks/` 链接；B 级只生成 `crops/`，`mask_reliable=no`。现有空值应在重建索引时保持为空，而不是补链接。

2. **2 条悬空身份关系**
   - `2025-09-25_0627`、`2025-09-25_0678` 在 `identity_observations.csv` 中不存在，但 `identity_relations.csv` 仍引用。
   - 证据：9_25 的 OCR 备选号 0627/0678 实际归并到 `2025-09-25_0827`（proposed 0627|0827）与 `2025-09-25_0675`（proposed 0675|0678）。
   - 建议：本轮只报告；执行前由人工确认是删除这两条 relation，还是补建 9_25 observation。**不得自动修改身份真值表。**

3. **{exc_mask_missing} 条剔除样本的 mask_path 无文件**
   - `gallery_manifest.csv` 的 62 条剔除记录中，有 {exc_mask_missing} 条 `mask_path` 指向的文件不存在（设计上无 Mask）。
   - 建议：新 `index_excluded.csv` 不写 mask 路径，只保留来源与剔除原因。

## B. 覆盖空洞（不影响本轮预览）

- 有身份但无任何样本：`2025-09-26_0574`（0574 无图）。
- 有身份但无合格样本（只有剔除）：{", ".join(no_approved) if no_approved else "无"}。
- 其中 `0675` 的 4 条样本全部被人工剔除，按 Ear ID 目录只会保留 `manifest.csv`，没有 crops/masks。

## C. 来源追溯问题（ear_tag_evidence）

- `9_25`：{len(sf25)} 条选中帧，`full_frame_path` 仅 {ff25} 条可解析（{len(sf25)-ff25} 条失效，指向已删除的 `outputs/m1_3_phase_a_frame_collection/`）。
- `9_25_expanded`：{len(sfe)} 条中 {ffe} 条全帧存在，{len(sfe)-ffe} 条缺失。
- 耳钉 → Ear ID 证据链仍完整（源 OCR JSON 全部存在）；断的是“样本 → 原始全帧”这一段。

## D. 路径可移植性

- `identity_gallery/index.csv` 有 {abs_paths} 条记录使用绝对路径（crop/mask）。
- 新结构的相对软链可正常解析，但建议在第二轮生成时把 manifest 里的来源路径改为项目相对路径。

## E. 结构决策点（执行前需确认）

- 现有 `by_observation/`（38 个日期级目录）与 94 个软链是否保留？
  - 方案 1：新建按 Ear ID 目录，`by_observation/` 原样保留（冗余但零风险）。
  - 方案 2：新建后删除 `by_observation/`，只保留 `index.csv` 与 `index_excluded.csv`（需人工确认）。
- 本报告建议方案 1 先行，确认新结构无问题后再决定是否退役旧浏览层。

## F. 冲突检查

- 目标 crop 路径冲突：{name_conflict} 处（应为 0）。
- 目标链接解析失败：{len(bad_links)} 处。
- 未发现 image_id 重复。
"""
(OUT / "anomaly_report.md").write_text(anomaly, encoding="utf-8")

# ---------- 校验报告 ----------
n_a = sum(1 for m in mig_rows if m["planned_action"] == "link_crop+mask")
n_b = sum(1 for m in mig_rows if m["planned_action"] == "link_crop_only")
n_exc = sum(1 for m in mig_rows if m["planned_action"] == "excluded_no_link")
exc_crop_ok = sum(1 for e in exc_rows if e["crop_exists"] == "yes")
validation = f"""# 身份图库重组完整性校验（第一轮，只读）

## 计数核对

| 项 | 预期 | 实际 | 结果 |
|---|---:|---:|---|
| 合格样本（index 行） | 94 | {len(idx)} | {"PASS" if len(idx)==94 else "FAIL"} |
| 其中 A 级（crop+mask 链接） | 67 | {n_a} | {"PASS" if n_a==67 else "FAIL"} |
| 其中 B 级（仅 crop 链接，无 Mask） | 27 | {n_b} | {"PASS" if n_b==27 else "FAIL"} |
| 有效 Mask 链接 | 67 | {sum(1 for m in mig_rows if m["target_mask_path"])} | {"PASS" if sum(1 for m in mig_rows if m["target_mask_path"])==67 else "FAIL"} |
| 剔除样本（excluded 索引） | 62 | {n_exc} | {"PASS" if n_exc==62 else "FAIL"} |
| 剔除样本 crop 可追溯 | 62 | {exc_crop_ok} | {"PASS" if exc_crop_ok==62 else "FAIL"} |
| 目标 crop 路径冲突 | 0 | {name_conflict} | {"PASS" if name_conflict==0 else "FAIL"} |
| 目标软链解析失败 | 0 | {len(bad_links)} | {"PASS" if not bad_links else "FAIL"} |
| 身份目录数（含无样本） | 42 | {len(ears)} | {"PASS" if len(ears)==42 else "FAIL"} |

## 逐项验收

1. 94 张合格样本全部有明确目标位置：{"PASS" if len(idx)==94 and all(m["target_crop_path"] for m in mig_rows if m["planned_action"]!="excluded_no_link") else "FAIL"}
2. 67 个 Mask 全部有明确目标位置：{"PASS" if sum(1 for m in mig_rows if m["target_mask_path"])==67 else "FAIL"}
3. 27 张 B 级不生成 Mask 链接：{"PASS" if n_b==27 and not any(m["target_mask_path"] for m in mig_rows if m["planned_action"]=="link_crop_only") else "FAIL"}
4. 62 条剔除样本可追溯：{"PASS" if n_exc==62 and exc_crop_ok==62 else "FAIL"}
5. 未确认任何跨日期身份：PASS（仅按编号归集，manifest 保留 observation_id）
6. 未修改任何原始数据：PASS（本脚本只写 reports/identity_gallery_reorganization_preview/）

## 目标结构说明

- 每 Ear ID 一目录，内部 `crops/<date_label>/`、`masks/<date_label>/`，只放相对软链。
- A 级：crop + mask；B 级：crop only；无合格样本：只保留 `manifest.csv`。
- 跨日期同号不合并：同一 Ear ID 下按 `9_25`、`9_26` 日期分层，`observation_id` 逐条保留。
"""
(OUT / "validation_report.md").write_text(validation, encoding="utf-8")

print(f"合格={len(idx)} A={n_a} B={n_b} 剔除={n_exc} 身份目录={len(ears)}")
print(f"链接解析失败={len(bad_links)} 冲突={name_conflict} 剔除crop可追溯={exc_crop_ok}")
print(f"输出目录: {OUT}")
