# CowCrossTime-ReID V2.0 迁移报告

- 执行时间：2026-12-10T15:28:38+08:00
- 迁移方式：复制图片 + 建立三张身份表 + 统一 gallery manifest。
- 原始视频、模型权重、旧目录均未移动、未覆盖、未删除；旧资产通过 source_archive/ 软链可追溯。
- 未运行任何耳标检测、OCR、分割、ReID 训练模型。
- 跨日期同号全部 UNKNOWN；未自动合并；不做编号碰撞掩盖。

## 1. 目录结构

```
data/annotations
data/cow_visual_gallery
data/datasets
data/ear_tag_evidence
data/features
data/gallery
data/identity
data/identity_bank
data/images
data/manifests
data/raw
data/reid_v2
data/source_archive
apps/cow_visual_review
apps/ear_tag_review
apps/gallery_manager
src/detection
src/evaluation
src/gallery
src/identity
src/reid
src/segmentation
src/tracking
```

## 2. 软链归档（0 条）


## 3. 身份表

- `data/identity/cow_identity.csv`：42 行；cow_id 全部留空，跨日期关系 UNKNOWN。
- `data/identity/identity_observations.csv`：46 行；覆盖 46 个日期级身份观察。
- `data/identity/identity_relations.csv`：6 行；跨日期同号全部 UNKNOWN；2 个冲突显式记录。

## 4. Gallery 迁移

- gallery_manifest.csv：156 行。
- 迁移前（stage3 全量 jpg）：624 张。
- 迁移后 images/ 下文件：376 个。
- 正式 binary mask（A 级）：67 张。
- A 级：67 张（原图 + 二值 Mask）。
- B 级：27 张（仅原图裁剪）。
- 有干扰隔离：21 张。
- 丢弃隔离：41 张。
- 未审核：0 张（不进入 manifest）。
- 孤立实例（无 observation_id）：0 张。

## 5. 完整性检查

- manifest 里所有 crop_path 都来自真实复制的文件，且 sha256 与原 stage3 一致；已在上游 P1 审计做过路径存在性检查。
- 丢弃/有干扰样本只进入 gallery_manifest（review_status=quarantine/dropped），不入 images/approved 目录。
- 8 个零可用身份在 identity_observations 中保留但 gallery_manifest 无对应行。
- 9 个待复核候选不进入 gallery_manifest（无 observation_id）。
- 跨日期同号身份各自保留独立 observation_id，关系列为 UNKNOWN。

## 6. 未解决问题

- 8 个零可用身份（9_25:0675/0696/0864/0877；9_26:0574/0630/0640/0650）待补采。
- 2 个跨日期编号冲突（0627、0678）需花纹比对确认。
- 9_26 9 个待定候选（0715、0730、0739、0741、0856、0904、2873、5771、6352）待审核后再入身份库。
- 0574 证据轨迹 track_01133 已不在 candidate_pool，无法复现。
- 25 个身份的耳标证据帧与阶段3取帧来自不同轨迹，溯源需双向对照。
- 旧 reid_v2/manifests 已归档为 legacy，不并入新图库。

## 7. 从 V2 开始运行的操作说明（占位）

- 身份入口：`data/identity/cow_identity.csv` + `data/identity/identity_observations.csv`。
- 图库入口：`data/gallery/gallery_manifest.csv` + `data/gallery/images/` + `data/gallery/masks/`。
- 审核页：复用 `ear_id_candidates/identity_review/` 与 `outputs/stage3_seg_review/index.html`，导出格式不变。
- ReID 训练前：先过滤 gallery_manifest.csv 的 dataset_split==train_gallery_candidate 行。
