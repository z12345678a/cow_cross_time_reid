# scripts/legacy 说明（仅标记，未移动任何脚本）

> 最后更新：2026-12-14
> **重要**：本目录只放这份说明，legacy 脚本已归档到 `archive/disputed_scripts/`（`review_weak_ids.py` 在 `archive/scripts_phase3_dc/`），不再参与主线运行。
> 2026-12-10 已删除 `data/cow_visual_gallery/` 和 `data/reid_v2/gallery_9_26_confirmed/`；依赖这两个目录的脚本仅作历史参考，无法再直接运行。

## 分类统计

| 类别 | 数量 |
|---|---:|
| V2 核心 | 5 |
| 数据/标注流水线（01–07） | 7 |
| 环境与初始化工具（00_*） | 3 |
| Legacy | 50 |
| **合计** | **65** |

## Legacy 脚本清单（49 个）

### A. M0 里程碑（26 个）

| 脚本 | 历史用途 | 已知旧目录依赖 |
|---|---|---|
| `m0_01_eartag_test_audit.py` | M0-1 耳标检测器独立测试集复测 | 无历史目录引用 |
| `m0_02_check_frames.py` | 抽帧完整性检查（迁移期存根） | `data/images`、`data/manifests` |
| `m0_03_select_cow_annotation.py` | 奶牛身体标注样本抽样（存根） | `data/annotations`、`data/images`、`data/manifests` |
| `m0_04_build_annotation_panel.py` | 人工标注材料生成（存根） | 无历史目录引用 |
| `m0_05_prepare_annotation.py` | 审计集预检 + 20 张试标清单 | `data/annotations`、`data/images`、`outputs/00_audit` |
| `m0_06_check_yolo_labels.py` | YOLO 标签完整性检查 | `data/annotations`、`outputs/00_audit` |
| `m0_07_import_ear_identity.py` | 9_25 耳标身份锚点迁移 | `data/identity`（旧锚点结构）、`outputs/00_audit` |
| `m0_08_extract_anchor_frames.py` | 抽取 15 个身份锚点完整帧 | `data/identity`（旧锚点结构） |
| `m0_09_audit_cow_detector.py` | 奶牛检测器审计 + 锚点帧推理 | `data/identity`、`outputs/step4a_cow_detector_audit` |
| `m0_10_audit_segmentation.py` | 实例分割候选方案审计 | `data/identity`、`outputs/01_segmentation`、`outputs/step4b1_segmentation_audit` |
| `m0_11_mask_quality_audit.py` | COCO 牛体 Mask 质量审计与去重 | `outputs/step4b1_segmentation_audit`、`outputs/step4b2_mask_quality` |
| `m0_12_associate_ear_mask.py` | Ear ID—Cow Mask 候选关联 | `data/identity`、`outputs/step4b1/step4b2_*` |
| `m0_13_manual_review.py` | Ear ID—Cow Mask 人工归属确认 | `data/identity`、`outputs/step4b1/step4b2_*` |
| `m0_14_tracking_pilot.py` | 跟踪测试集准备 | `data/identity`、`outputs/step4b*/step4c1_*` |
| `m0_15_tracker_compare.py` | ByteTrack vs BoT-SORT 对比 | `data/identity`、`outputs/step4b*/step4c1/step4c2_*` |
| `m0_16_identity_track_binding.py` | Ear ID—Cow Track 身份绑定 | `data/identity`、`outputs/step4b*/step4c1/step4c2/step4c3_*` |
| `m0_17_appearance_samples.py` | 牛体图像样本提取与质量审计 | `outputs/step4b*/step4c*/step4d1_*` |
| `m0_18_manual_sample_review_prep.py` | 牛体外观样本人工验收准备 | `outputs/step4c1/step4d1/step4d2_*` |
| `m0_19_review_assistant.py` | 人工审核辅助工具 | `outputs/step4c1/step4d2_*` |
| `m0_20_seg_10image_compare.py` | 10 张图片分割 A/B 对比 | `data/annotations`、`outputs/step4b3_seg_10image_compare` |
| `m0_21_export_coco_masks_yoloseg.py` | COCO Mask 导出 YOLO-seg | `outputs/step4b3/step4b4_*` |
| `m0_22_build_seg_review_materials.py` | 分割质量审核材料 | `outputs/step4b3/step4b4/step4b5_*` |
| `m0_23_build_m1_2_review_materials.py` | 首批 12 个候选 Mask 审核材料 | `data/identity`、`outputs/step4b1/step4b2/step4b6/step4b7_*` |
| `m0_24_fill_m1_2_review.py` | 写入 M1-2 人工审核结果 | `outputs/step4b7_m1_2_first_batch_review` |
| `m0_25_build_identity_registry_v1.py` | 第一版身份登记表与锚点表 | `data/identity`、`outputs/step4b*/step4c2_*` |
| `m0_26_build_identity_bank_v0.py` | 第一版个体分割图库 v0 | `data/identity_bank`、`outputs/step4b7_*` |

### B. M1.3 阶段（7 个）

| 脚本 | 历史用途 | 已知旧目录依赖 |
|---|---|---|
| `m1_3_step1_ear_tag_evidence_audit.py` | 9_25 全视频耳标证据审计 | `data/identity`、`outputs/m1_3_step1_evidence_audit` |
| `m1_3_phase_b_cow_segmentation.py` | 选中帧奶牛实例分割 | `data/ear_tag_evidence`、`outputs/01_segmentation`、`outputs/m1_3_phase_b_test` |
| `m1_3_phase_c_binding.py` | 耳标 bbox 与奶牛 Mask 关联候选 | `data/ear_tag_evidence`、`outputs/01_segmentation`、`outputs/m1_3_phase_c_binding` |
| `m1_3_phase_c2_head_aware_binding.py` | head-aware 候选重排 | `data/ear_tag_evidence`、`outputs/01_segmentation/02_bindings` |
| `m1_3_phase_c3_head_endpoint_binding.py` | head-aware 候选重排（终版） | `archive/binding_candidates.csv`、`data/ear_tag_evidence`、`outputs/01_segmentation/02_bindings` |
| `m1_3_phase_d_visual_database.py` | provisional 视觉库 + 传统花纹特征 | `data/cow_visual_gallery`、`data/ear_tag_evidence`、`data/features`、`outputs/01_segmentation/02_bindings/03_visual_database` |
| `m1_3_expand_925_gallery.py` | 9_25 图库扩展 | `data/cow_visual_gallery`、`data/ear_tag_evidence`、`data/features`、`data/raw`、`frames`、`outputs/03_visual_database/m1_3_step1_evidence_audit` |

### C. 9_26 专项（7 个）

| 脚本 | 历史用途 | 已知旧目录依赖 |
|---|---|---|
| `01_build_gallery_9_26.py` | 9_26 图库构建 | `data/cow_visual_gallery` |
| `02_build_full_inspection_9_26.py` | 9_26 全量检查页面 | `data/cow_visual_gallery` |
| `01_build_ear_tag_registration_9_26.py` | 9_26 耳标身份登记 | `outputs/09_reid_baseline` |
| `03_build_confirmed_gallery_9_26.py` | 9_26 人工确认图库 | `data/reid_v2` |
| `04_build_cross_date_queries_9_26.py` | 9_26 跨日期查询清单 | `outputs/09_reid_baseline`、`outputs/10_cross_date_925_926` |
| `05_recover_samples_9_26.py` | 9_26 关联失败样本恢复 | `data/cow_visual_gallery`、`data/reid_v2` |
| `06_improve_head_binding_9_26.py` | 9_26 头部绑定改进 | `data/cow_visual_gallery` |

### D. 图库与身份（4 个）

| 脚本 | 历史用途 | 已知旧目录依赖 |
|---|---|---|
| `03_build_gallery_viewer_9_25.py` | 9_25 图库浏览页 | `data/cow_visual_gallery`、`data/ear_tag_evidence`、`data/features`、`outputs/01_segmentation/02_bindings/03_visual_database` |
| `02_build_gallery_review.py` | 图库人工审核页 | `data/cow_visual_gallery`、`data/features`、`outputs/01_segmentation/02_bindings/03_visual_database` |
| `07_build_identity_adjudication.py` | 身份裁定页面 | `data/cow_visual_gallery`、`data/ear_tag_evidence`、`outputs/m1_3_phase_a_frame_collection` |
| `review_weak_ids.py` | 弱证据身份复核 | 无历史目录引用 |

### E. ReID 旧版（3 个）

| 脚本 | 历史用途 | 已知旧目录依赖 |
|---|---|---|
| `05_train_reid_baseline.py` | ResNet50+GeM+BNNeck 基线训练 | `data/cow_visual_gallery`、`data/features`、`outputs/09_reid_baseline` |
| `01_build_reid_v2_dataset.py` | 旧 ReID v2 数据集构建 | `data/cow_visual_gallery`、`data/features`、`data/reid_v2` |
| `02_build_reid_manifests.py` | 旧 ReID 清单构建 | `data/cow_visual_gallery`、`outputs/09_reid_baseline` |

### F. 评估（2 个）

| 脚本 | 历史用途 | 已知旧目录依赖 |
|---|---|---|
| `01_evaluate_expanded_9_25.py` | 9_25 扩展图库独立评估 | `data/cow_visual_gallery`、`data/features` |
| `02_evaluate_cross_date_9_26.py` | 9_26 跨日期检索评估 | `data/features`、`outputs/09_reid_baseline`、`outputs/10_cross_date_925_926` |

## 使用规则

1. **不要运行 legacy 脚本产出正式数据**；V2 身份与图库只由 `phase_d_features/03_migrate_data_v2.py` 生成。
2. **不要移动或删除 legacy 脚本**：路径以项目根为基准，移动会断。
3. legacy 脚本依赖的历史目录大部分保留；`data/cow_visual_gallery/` 和 `data/reid_v2/gallery_9_26_confirmed/` 已于 2026-12-10 删除，引用这两个目录的脚本不可再直接运行。
4. 如需复现历史实验，先按脚本头部的输入输出说明确认依赖仍存在，再运行。
5. 新的替代关系：
   - 身份表 → `data/identity/`（V2）
   - 图库 → `data/gallery/gallery_manifest.csv`（V2）
   - 审计 → `archive/scripts_phase3_dc/build_identity_data_index.py`（已停用）
   - 迁移 → `phase_d_features/03_migrate_data_v2.py`
   - 图库统计 → `archive/disputed_scripts/v2_gallery_stats.py`
