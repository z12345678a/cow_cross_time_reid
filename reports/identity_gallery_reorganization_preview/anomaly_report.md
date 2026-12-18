# 身份图库重组异常报告（第一轮，只读）

生成时间：2026-12-14T21:03:21+08:00
范围：`data/gallery`、`data/identity_gallery`、`data/identity`、`data/ear_tag_evidence`

## A. 需在执行前修正的清单问题

1. **27 条 B 级记录的 link_mask 为空**
   - 现状：`identity_gallery/index.csv` 中 27 条 `grade=B_crop_only` 记录的 `link_mask` 字段为空字符串（并非指向坏文件）。
   - 复核数据：空值 27 条、指向不存在文件的链接 0 条、图片链接失效 0 条。
   - 建议：新结构只为 A 级生成 `masks/` 链接；B 级只生成 `crops/`，`mask_reliable=no`。现有空值应在重建索引时保持为空，而不是补链接。

2. **2 条悬空身份关系**
   - `2025-09-25_0627`、`2025-09-25_0678` 在 `identity_observations.csv` 中不存在，但 `identity_relations.csv` 仍引用。
   - 证据：9_25 的 OCR 备选号 0627/0678 实际归并到 `2025-09-25_0827`（proposed 0627|0827）与 `2025-09-25_0675`（proposed 0675|0678）。
   - 建议：本轮只报告；执行前由人工确认是删除这两条 relation，还是补建 9_25 observation。**不得自动修改身份真值表。**

3. **62 条剔除样本的 mask_path 无文件**
   - `gallery_manifest.csv` 的 62 条剔除记录中，有 62 条 `mask_path` 指向的文件不存在（设计上无 Mask）。
   - 建议：新 `index_excluded.csv` 不写 mask 路径，只保留来源与剔除原因。

## B. 覆盖空洞（不影响本轮预览）

- 有身份但无任何样本：`2025-09-26_0574`（0574 无图）。
- 有身份但无合格样本（只有剔除）：0574, 0630, 0640, 0650, 0675, 0864, 0877。
- 其中 `0675` 的 4 条样本全部被人工剔除，按 Ear ID 目录只会保留 `manifest.csv`，没有 crops/masks。

## C. 来源追溯问题（ear_tag_evidence）

- `9_25`：96 条选中帧，`full_frame_path` 仅 0 条可解析（96 条失效，指向已删除的 `outputs/m1_3_phase_a_frame_collection/`）。
- `9_25_expanded`：230 条中 156 条全帧存在，74 条缺失。
- 耳钉 → Ear ID 证据链仍完整（源 OCR JSON 全部存在）；断的是“样本 → 原始全帧”这一段。

## D. 路径可移植性

- `identity_gallery/index.csv` 有 94 条记录使用绝对路径（crop/mask）。
- 新结构的相对软链可正常解析，但建议在第二轮生成时把 manifest 里的来源路径改为项目相对路径。

## E. 结构决策点（执行前需确认）

- 现有 `by_observation/`（38 个日期级目录）与 94 个软链是否保留？
  - 方案 1：新建按 Ear ID 目录，`by_observation/` 原样保留（冗余但零风险）。
  - 方案 2：新建后删除 `by_observation/`，只保留 `index.csv` 与 `index_excluded.csv`（需人工确认）。
- 本报告建议方案 1 先行，确认新结构无问题后再决定是否退役旧浏览层。

## F. 冲突检查

- 目标 crop 路径冲突：0 处（应为 0）。
- 目标链接解析失败：0 处。
- 未发现 image_id 重复。
