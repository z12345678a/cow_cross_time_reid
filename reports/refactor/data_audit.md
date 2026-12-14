# 数据职责与引用关系审计

## 目录大小

| 目录 | 大小 | 文件数 | 职责 | 是否正式 |
|---|---|---|---|---|
| data/images/ | 7.1G | 4898 | 原始抽帧（9_25/9_26/9_27/9_28/9_29/11_2/11_3） | ✅ 原始 |
| data/gallery/ | 202M | 471 | 正式图库（crop+mask+manifest 156 rows） | ✅ 正式 |
| data/reid_v2/ | 93M | 1510 | ReID V2 冻结数据集（370×3 images + 7 manifests） | ✅ 冻结成品 |
| data/identity_gallery/ | 1.3M | 40 | 图库索引（94 rows, crop/mask SHA256） | ✅ 索引 |
| data/identity/ | 32K | 4 | 身份表（cow_identity 42 rows, observations 46, relations 6） | ✅ 身份依据 |
| data/features/ | 1.5M | 320 | ReID 特征提取产物（规模小，可能半成品） | ⚠️ 待确认 |
| data/manifests/ | 2.6M | 5 | 数据集校验和清单 | ✅ 正式 |
| data/annotations/ | 1.1G | 1066 | 人工标注工作区（含 images 副本） | ✅ 审核证据 |

## 引用链

identity_registry.csv (外部 62 rows, Ear ID 真实主键)
  ↓ 9_25/9_26 confirmed 身份
gallery_manifest.csv (data/gallery/, 156 rows, crop+mask+sha256)
  ↓ 合格样本 (review_decision='ok', visual_grade='A')
identity_gallery/index.csv (94 rows, crop_path/mask_path by Ear ID)
  ↓
data/reid_v2/manifests/train_candidates.csv (123 rows, 9_25 reference)
  + data/reid_v2/manifests/cross_date_query.csv (50 rows, 9_26 query)

断裂点: data/reid_v2/manifests/*.csv 的 source_original_path 指向已删除的 data/cow_visual_gallery/，但 processed images 在 data/reid_v2/images/ 下独立存在（1110 PNG），可独立使用。

## 关键问题

1. gallery_manifest.csv 含硬编码绝对路径（第 21 列 source_decision_csv）
2. reid_v2 是冻结成品但跨日期 query 严重偏斜（50 张 query 中 39 张来自 9_26/0795）
3. identity_gallery 与 gallery_manifest 功能重叠：两者都按 (date, ear_id) 组织样本；identity_gallery 更精简，gallery_manifest 含完整审核记录
4. data/features/ 仅 1.5M 提示 ReID 特征提取可能未完整

## 建议

- 保留四类数据身份 (identity/ gallery/ datasets/ manifests)，但 datasets/ 目录可在未来重命名，当前 reid_v2 作为唯一数据集版本
- 数据 CSV 中的绝对路径在下次构建时应改为相对路径
- identity_gallery 和 gallery_manifest 的关系需明确：gallery_manifest 是源，identity_gallery 是精简索引
