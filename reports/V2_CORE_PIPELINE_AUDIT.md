# V2 核心流程审计报告

> 审计日期：2026-12-10
> 审计范围：`scripts/README.md` 中标记的 6 个 V2 核心脚本
> 审计方式：只读代码与文件核对；未运行任何会写文件或覆盖数据的流程
> 数据快照：以 2026-12-10 当前磁盘状态为准

---

## 一、结论摘要

**当前 V2 具备可继续执行的数据链路，但不具备严格意义上的完整可复现链路。**

- 可执行：5 个脚本（审计、迁移、校验、分割审核页、图库统计）在固定服务器路径下能按序跑通，产物齐全。
- 不可复现：存在 2 个 P0 口径错误、5 个证据路径断裂、无输入/输出版本与哈希快照、重跑会直接覆盖产物。
- 第 6 个脚本 `build_identity_data_index.py` 实际依赖旧图库/旧 manifests，产物停留在 12:58，早于 9_25 审核完成时间，**不应计入 V2 核心链路**。

---

## 二、实际执行顺序

```text
① 耳标审核（外部项目）
   ear_tag_review_925/926_decisions.csv
        ↓
② build_segmentation_review.py        ← 可选：重跑分割；--page-only 只重建页面
   outputs/stage3_seg_review/{date}/{ear}/{track}_f{frame}/*.jpg
   outputs/stage3_seg_review/instances.csv
   outputs/stage3_seg_review/index.html
        ↓
③ 人工审核分割（页面导出）
   cow_seg_review_decisions.csv
        ↓
④ validate_seg_review_decisions.py
   outputs/stage3_seg_review/decisions/seg_review_summary.md
   outputs/stage3_seg_review/selected_cow_crops.csv
        ↓
⑤ audit_v2_data_assets.py（只读输入，写审计产物）
   outputs/00_audit/v2_migration/*.csv + data_integrity_report.md
        ↓
⑥ v2_migrate_data.py
   data/identity/{cow_identity,identity_observations,identity_relations}.csv
   data/gallery/gallery_manifest.csv + images/masks/quarantine
        ↓
⑦ v2_gallery_stats.py（只读，输出 stdout）
```

`build_identity_data_index.py` 不在上述链路中，详见第五节。

---

## 三、逐脚本审计

### 1. `audit_v2_data_assets.py`

| 项 | 内容 |
|---|---|
| 功能 | 只读扫描两个项目，生成资产、身份、图片、迁移映射 4 份 CSV 和 1 份完整性报告 |
| 输入 | 耳标 decisions（925/926、identity_map、change_candidates、review.csv、registry）、`stage3/instances.csv`、`selected_cow_crops.csv`、`cow_seg_review_decisions.csv`、stage3 图片 |
| 输出 | `outputs/00_audit/v2_migration/{asset_inventory,identity_inventory,image_inventory,migration_mapping}.csv`、`data_integrity_report.md` |
| 与身份表关系 | 只读身份来源，不写 `data/identity/` |
| 与图库关系 | 只读 stage3 图片路径，不写 `data/gallery/` |
| 实际状态 | 已运行，5 份产物存在，时间 14:37，晚于审核输入 |
| 结论 | 功能完成；但无版本号/输入哈希，重跑直接覆盖 |

问题：

- 硬编码项目根：`audit_v2_data_assets.py:19-21` 固定 `/data1/cow_multiview_new`，换机器不可运行。
- 无 `--dry-run`、无输出版本目录，重跑会覆盖 `v2_migration/` 全部产物。

### 2. `v2_migrate_data.py`

| 项 | 内容 |
|---|---|
| 功能 | 读取审计 CSV 与 stage3 图片，生成身份三表和图库清单，复制图片与二值 Mask |
| 输入 | `outputs/00_audit/v2_migration/identity_inventory.csv`、`image_inventory.csv`、`asset_inventory.csv`、`data_integrity_report.md`；stage3 裁剪图 |
| 输出 | `data/identity/` 三表、`data/gallery/gallery_manifest.csv`、`images/`、`masks/`、`quarantine/`、`source_archive/` 软链、`reports/v2_migration_report.md` |
| 与身份表关系 | **写入者**：42 行 cow_identity、46 行 observations、6 行 relations |
| 与图库关系 | **写入者**：156 行 manifest、94 张 approved（A67+B27）、21 隔离、41 丢弃、67 张二值 Mask |
| 实际状态 | 已运行，产物时间 15:28；crop 路径逐行存在（0 缺失）、crop SHA256 重复 0 组 |
| 结论 | 功能完成；字段口径存在 P0/P1 问题 |

问题：

- **P0：`observation_id` 格式错误**。`v2_migrate_data.py:89-94` 生成逻辑会得到 `2025-09-25-9_0770`，与约定的 `2025-09-25_0770` 不一致；实际 46 条全部不符合规范。
- **P1：`evidence_path` 断裂 5 条**：0830、0854、0864、0877（9_25）和 0699（9_26）指向的耳标证据目录不存在。
- **P2：字段语义不一致**：`original_ocr_id` 写入的是候选合并串（如 `0675|0678`），不是 OCR 读数；`review_status` 写入 `confirmed/corrected`，不是 `human_confirmed`。
- **P2：文案错误**：`v2_migrate_data.py:204` 的 `UNLESS 花纹比对确认` 应为“未经花纹比对确认”。
- **P1：无版本/覆盖保护**：重跑会覆盖身份三表、gallery_manifest 和迁移报告；图片复制会跳过已存在文件，但清单会重写。
- 代码小问题：`img = csv_load(IMG_INV)` 未使用（`v2_migrate_data.py:158`）。

### 3. `v2_gallery_stats.py`

| 项 | 内容 |
|---|---|
| 功能 | 统计可用图的逐 observation 分布 |
| 输入 | `data/identity/identity_observations.csv`、`data/gallery/gallery_manifest.csv` |
| 输出 | 仅 stdout，不写文件 |
| 与身份表关系 | 只读 |
| 与图库关系 | 只读 |
| 实际状态 | 已实际运行成功 |
| 结论 | **当前唯一完全只读、可安全重复运行的 V2 脚本** |

实际统计：94 张可用图，分布在 38 个 observation、35 个 ear_id；10 个 observation 仅 1 张；8 个 observation 为 0 张。

### 4. `validate_seg_review_decisions.py`

| 项 | 内容 |
|---|---|
| 功能 | 校验分割审核 CSV，生成汇总并按 A/B/隔离导出可用清单 |
| 输入 | `cow_ear_tag_detection/.../decisions/cow_seg_review_decisions.csv`、`outputs/stage3_seg_review/instances.csv` |
| 输出 | `outputs/stage3_seg_review/decisions/seg_review_summary.md`、`outputs/stage3_seg_review/selected_cow_crops.csv` |
| 与身份表关系 | 不直接读写身份表 |
| 与图库关系 | 生成 A/B 清单，是迁移的上游依据之一 |
| 实际状态 | 已运行，产物时间 14:23；94 条可用清单 |
| 结论 | 主流程可用；但零可用统计有 P0 口径错误 |

问题：

- **P0：零可用身份统计错误**。`validate_seg_review_decisions.py:117-121` 的 `by_id` 只按 `ear_id` 聚合，跨日期合并，导致 0696 被 9_26 的可用图掩盖、0574 因无实例而漏计；汇总写“6 个”，实际为 **8 个**。
- **P2：VALID 仍包含 `pattern_blur`**（`validate_seg_review_decisions.py:26`），但审核页已移除该选项，字段契约已不一致。
- 重跑会覆盖 `seg_review_summary.md` 和 `selected_cow_crops.csv`。

### 5. `build_segmentation_review.py`

| 项 | 内容 |
|---|---|
| 功能 | 用 YOLOv8-seg 对已确认耳标帧做牛体分割，生成审核页面；`--page-only` 仅重建页面 |
| 输入 | `candidate_pool/{date}/track_*/ocr_results.json`、`raw_videos/{date}.mp4`、`external/yolov8s-seg.pt`、耳标 decisions |
| 输出 | `outputs/stage3_seg_review/{date}/{ear}/{track}_f{frame}/` 4 张 jpg、`instances.csv`、`index.html` |
| 与身份表关系 | 不读写身份表；ear_id 来自耳标 decisions |
| 与图库关系 | 生成 V2 图库的源图片 |
| 实际状态 | 推理已完成：624 张 jpg、156 条 instances；页面 14:22 重建 |
| 结论 | 功能完成；完整重跑有覆盖风险 |

问题：

- **P1：默认运行会重跑模型并覆盖 `instances.csv`、624 张图片和页面**；只有 `--page-only` 是安全的页面重建。
- 依赖硬编码：`build_segmentation_review.py:29-36` 固定工作区、模型路径、输出目录。
- 0574 虽有 decisions，但 candidate_pool 无对应轨迹，无法生成分割实例——这是 0574 零可用的直接原因。

### 6. `build_identity_data_index.py`

| 项 | 内容 |
|---|---|
| 功能 | 汇总 9_25/9_26 身份在旧图库、旧特征、旧 manifests 中的覆盖情况 |
| 输入 | 旧 registry、`data/cow_visual_gallery/9_25_expanded`、`data/reid_v2/gallery_9_26_confirmed`、旧 9_26 图库、`data/features/9_25_expanded`、`train_candidates.csv`、`cross_date_query.csv` |
| 输出 | `outputs/00_audit/identity_data_index.csv` / `.md` |
| 与 V2 身份表关系 | 不读写 `data/identity/` |
| 与 V2 图库关系 | 不读写 `data/gallery/`，只读旧图库 |
| 实际状态 | **产物 62 行，时间 12:58，早于 9_25 审核完成（13:21）和迁移（15:28）** |
| 结论 | 实为 **legacy 汇总脚本**，不是 V2 核心链路成员；输出已过期 |

问题：

- 依赖旧目录（`build_identity_data_index.py:27-33`），与 V2 的 46 个 observation 口径不一致（旧索引 62 行）。
- 产物未随 9_25 审核更新，不能作为当前身份清单。
- 建议在文档中移出 V2 核心 6 个脚本，标记为 legacy/参考工具。

---

## 四、跨脚本数据一致性检查

| 检查项 | 实际结果 | 判定 |
|---|---:|---|
| observation_id 唯一 | 46 / 46 | 通过 |
| observation_id 格式符合 `YYYY-MM-DD_ear` | 0 / 46 | **不通过** |
| cow_identity 行数 | 42 | 占位表，符合预期 |
| cow_id 非空 | 0 | 通过（跨日期 UNKNOWN） |
| identity_relations 行数 / UNKNOWN | 6 / 6 | 通过 |
| gallery manifest 行数 | 156 | 通过 |
| image_id 唯一 | 156 / 156 | 通过 |
| A 级 / B 级 / 隔离 / 丢弃 | 67 / 27 / 21 / 41 | 通过 |
| A+B 可用 | 94 | 通过 |
| manifest 中 observation 数 | 45（缺 0574） | 通过但不完整 |
| crop_path 缺失 | 0 / 156 | 通过 |
| crop SHA256 重复组 | 0 | 通过 |
| 二值 Mask | 67 png + 27 占位 | 通过 |
| 零可用 observation | 8 | 通过（但 validate 汇总结论为 6） |
| evidence_path 缺失 | 5 | **不通过** |
| review_status 取值 | 44 confirmed + 2 corrected | 语义与契约不一致 |

---

## 五、完成度矩阵

| 脚本 | 脚本存在 | 已实际运行 | 产物存在 | 产物与当前输入一致 | 可安全重跑 |
|---|---|---|---|---|---|
| audit_v2_data_assets.py | ✅ | ✅ | ✅ | ✅（14:37） | ❌ 覆盖产物 |
| v2_migrate_data.py | ✅ | ✅ | ✅ | ✅（15:28） | ❌ 覆盖身份/图库 |
| v2_gallery_stats.py | ✅ | ✅ | stdout | ✅ | ✅ 只读 |
| validate_seg_review_decisions.py | ✅ | ✅ | ✅ | ⚠️ 零可用统计错误 | ❌ 覆盖产物 |
| build_segmentation_review.py | ✅ | ✅ | ✅ | ✅ | ⚠️ 仅 `--page-only` 安全 |
| build_identity_data_index.py | ✅ | ✅（历史） | ✅（12:58） | ❌ 已过期 | ⚠️ 可运行但不属 V2 |

---

## 六、问题清单（按严重度）

### P0（影响口径正确性）

1. **observation_id 格式错误**：46/46 为 `2025-09-25-9_0770`，约定为 `2025-09-25_0770`。位置：`v2_migrate_data.py:89-94`。
2. **零可用身份统计错误**：validate 汇总 6 个，实际 8 个。位置：`validate_seg_review_decisions.py:117-121`。

### P1（影响可追溯/可复现）

3. **evidence_path 断裂 5 条**：0830、0854、0864、0877、0699。
4. **build_identity_data_index.py 被误列为 V2 核心**：依赖旧图库/旧 manifests，输出 62 行且过期。
5. **无版本与哈希快照**：身份表、gallery_manifest 无版本号/输入哈希；audit/migrate/validate 重跑直接覆盖。
6. **0574 无分割实例**：candidate_pool 无对应轨迹，图库无法补出该 identity。

### P2（字段/文档一致性）

7. `review_status` 与 `original_ocr_id` 语义不符合契约。
8. 5 个脚本硬编码绝对路径（audit、migrate、validate、build_seg、stats）。
9. `evidence_summary` 文案 `UNLESS` 笔误。
10. validate 的 VALID 仍包含已移除的 `pattern_blur`。
11. `v2_migrate_data.py` 存在未使用变量 `img`。

---

## 七、最终结论

**问题：当前 V2 是否具备完整、可复现的运行链路？**

**答：部分具备。**

- **数据链路已跑通**：从耳标 decisions → 分割实例/图片 → 人工审核 → 校验 → 审计 → 身份三表/图库，5 个脚本按序执行，全部关键产物存在；94 张可用图路径与哈希一致。
- **不属于完整可复现**：
  1. observation_id 违反已写明的格式契约；
  2. 零可用统计与真实数据不一致；
  3. 5 个身份的证据路径断裂；
  4. 无版本/哈希快照与覆盖保护；
  5. 6 个“V2 核心”中有 1 个实际是 legacy 旧索引。

在上述 P0/P1 修复前，V2 可以继续“在当前机器上手动执行”，但不能作为“任何人按文档即可复现”的完整链路。修复建议见下一节，本轮不执行。

---

## 八、建议修复顺序（仅建议，未执行）

1. 修正 `obs_id()` 生成规则；历史 46 条不改数据，先生成映射或在 v2.1 迁移中重写。
2. 修正 validate 的零可用统计为按 `(date, ear_id)` 聚合。
3. 为 5 条缺失 evidence_path 补目录或显式标记 `UNKNOWN`。
4. 把 `build_identity_data_index.py` 从 V2 核心清单移到 legacy 参考工具。
5. 给 audit/migrate/validate 增加 `--dry-run`、输出版本目录和输入 SHA256 清单。
6. 对 0574 与 8 个零可用身份制定补采计划。
7. 修复如上 P2 文案与字段语义问题。

---

*本报告只读生成，未修改任何代码、数据、图库或历史 outputs。*
