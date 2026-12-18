# Phase 0 身份与数据审计

生成时间：2026-12-14T23:15:09+08:00
审计范围：`data/gallery`、`data/identity`、`data/identity_gallery`、`data/ear_tag_evidence`、`data/reid_v2`、`data/images`、`configs/datasets/cows_2026.yaml`
数据口径：只统计 `gallery_manifest.csv` 中 `review_status=approved` 的样本为有效样本；`A`=有 Mask，`B_crop_only`=仅裁剪。

## 一、身份统计

| 指标 | 数值 |
|---|---:|
| Ear ID 总数 | 42 |
| 有有效样本的身份 | 35 |
| 无任何有效样本的身份 | 7（0574, 0630, 0640, 0650, 0675, 0864, 0877） |
| 有效样本总数 | 94 |
| A 级（Mask） | 67 |
| B 级（仅 crop） | 27 |
| 实际存在 Mask 文件 | 67 |
| 剔除样本 | 62 |
| 日期级 observation | 46 |

### 各日期登记情况

| 日期 | 有身份样本 | A | B | 剔除 | 帧数（data/images） | 身份登记 |
|---|---:|---:|---:|---:|---:|---|
| 9_25 | 15 | 29 | 9 | 27 | 683 | 有 |
| 9_26 | 23 | 38 | 18 | 35 | 688 | 有 |
| 9_27 | 0 | 0 | 0 | 0 | 709 | 无 |
| 9_28 | 0 | 0 | 0 | 0 | 698 | 无 |
| 9_29 | 0 | 0 | 0 | 0 | 682 | 无 |
| 11_2 | 0 | 0 | 0 | 0 | 719 | 无 |
| 11_3 | 0 | 0 | 0 | 0 | 719 | 无 |

### 身份真值状态

- `cow_identity.cow_id`：42/42 为空，当前身份以 Ear ID 为唯一键。
- `identity_observations.review_status`：{'confirmed': 44, 'corrected': 2}，全部经过人工确认。
- `identity_relations`：6 条，全部 `{'UNKNOWN': 6}`，可靠跨日期关系 **0** 条。
- 关联来源：耳标证据 `ear_id_candidates/<date>/<ear_id>`，审核来源字段见 `phase0_identity_statistics.csv: association_source`。

## 二、跨日期身份交集

- 9 月训练日期与 `11_2` 的共同 Ear ID：**0**（11_2 无身份登记）。
- 9 月训练日期与 `11_3` 的共同 Ear ID：**0**（11_3 无身份登记）。
- `9_29` 与 11 月测试日期交集：**0**（9_29 无身份登记）。
- 只在测试日期出现的 Ear ID：**0**。
- 只有单日期身份观测（observation）的身份：**38** 个；有 2 个日期观测的身份：**4** 个（0696, 0699, 0770, 0795）。
- 只有单日期有效样本的身份：**32** 个。
- 9_25 与 9_26 有效样本同编号：**3** 个（0699, 0770, 0795）；有双日期身份观测的 **4** 个（0696, 0699, 0770, 0795），但 6 条关系全部 UNKNOWN，**可靠交集为 0**。
  - 说明：0696 在 9_25 有身份观测，但 9_25 样本全部被剔除，因此有效样本层不重叠。
  - 另有 2 个悬空关系编号（0627, 0678）只存在于 relations 表，对应 observation 不存在。

## 三、训练数据可用性

| 指标 | 数值 |
|---|---:|
| 有效样本 ≥ 2 的身份（可做 Triplet） | 26 |
| A 级 Mask ≥ 2 的身份 | 19 |
| A 级 Mask ≥ 3 的身份 | 12 |
| 有 2 个日期观测的身份 | 4 |
| 可靠跨日期 Query-Gallery 对 | 0 |

可用但需注意：
- `0675` 在正式 gallery 中 0 条有效样本（4 条全部剔除）；`0574` 无任何样本。
- 7 个身份没有有效样本，不能进入训练。
- ReID V2 清单存在 50 条 query / 123 条 reference 的跨日期候选，但 query 的 `identity_status` 分布为 {'auto_confirmed': 50}，**不能视为已确认跨日期身份**。

## 四、冲突与待裁定

- `0675`：身份 confirmed，但 4 条样本全部被剔除，正式 gallery 中 0 条有效样本。
- `0574`：身份 confirmed，但没有任何样本记录。
- `0696`：9_25 有身份 observation，但 9_25 样本全部被剔除；有效样本只在 9_26。
- `0864` / `0877`：`review_status=corrected`，但样本全部被剔除，0 条有效样本。
- 悬空关系：`identity_relations` 引用了不存在的 observation（2025-09-25_0627, 2025-09-25_0678），本轮只报告，不修改身份表。
- 同一帧多身份：9_25 第 38970 帧同时出现 0795（track 949）与 0700（track 950），属多牛同帧，不是重复样本。
- 27 条 B 级样本没有 Mask，只能用于外观/花纹层面的训练或检索，不能用于 Mask 监督。

## 五、数据泄漏

详见 `phase0_data_leakage_audit.md`。摘要：

- 同图重复：crop_sha256 重复 0 组；mask_sha256 重复 0 组。
- 同一 (video_id, frame_id) 多行：1 组。
- 不同日期复用同一图片：0 组。
- 同 observation + 同 track 多样本：23 个 track。
- 同身份近重复（dHash ≤4）：13 对；跨身份近重复：0 对。
- 训练/验证/测试：ReID 身份样本只存在于 train 日期（9_25/9_26），val/test 无身份样本，因此不存在身份级重叠；但也意味着**当前无法做跨日期测试**。

## 六、结论：是否具备 Re-ID 基线训练条件

**部分具备。**

- 可用于**同日/跨日身份分类与 Triplet 基线**：26 个身份、94 张有效样本、67 个 Mask。
- **不具备**严谨的跨日期评测条件：9_27/9_28 未做身份登记，9_29/11_2/11_3 完全没有 Ear ID；9_25/9_26 的 4 个同编号身份关系仍是 UNKNOWN。
- 建议先完成 9_27 身份登记与跨日期裁定，再冻结评测协议；当前 `phase0_split_candidate.json` 只是候选。

## 七、可追溯性

- 每个身份的逐图 `image_id` 已写入 `phase0_identity_statistics.csv` 的 `approved_image_ids`。
- 样本级来源见 `data/gallery/gallery_manifest.csv`（`image_id, observation_id, track_id, frame_id, crop_path, mask_path, source_stage3_folder`）。
- 身份级来源见 `data/identity/identity_observations.csv` 的 `evidence_path` 与 `review_source`。
