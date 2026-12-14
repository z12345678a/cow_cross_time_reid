# scripts/ 脚本索引

> 最后更新：2026-12-10
> 说明：本目录当前是项目的**实际执行入口**。`src/`、`apps/` 仍是 V2 空骨架，暂未迁入代码。
> 本文件只做索引，不移动任何脚本。历史脚本统一标记为 legacy，保留可追溯。

## 分类统计（与实际文件核对）

| 类别 | 数量 | 说明 |
|---|---:|---|
| V2 核心 | 5 | 当前身份/图库/审计入口 |
| 数据与标注流水线 | 7 | `01_*` ~ `07_*` |
| 环境与初始化工具 | 3 | `00_*` |
| Legacy | 50 | 历史探索流水线，仅在原位置标记 |
| **合计** | **65** | 与 `ls scripts/*.py \| wc -l` 一致 |

## 当前应优先使用（V2 核心，5 个）

| 脚本 | 作用 | 读写 |
|---|---|---|
| `audit_v2_data_assets.py` | P1 只读审计两个项目，生成 5 份资产报告 | 只读，输出到 `outputs/00_audit/v2_migration/` |
| `v2_migrate_data.py` | 基于审计结果生成身份三表与图库清单，复制图片 | 只读源数据，写 `data/identity/`、`data/gallery/` |
| `v2_gallery_stats.py` | 统计可用图逐身份分布 | 只读 |
| `validate_seg_review_decisions.py` | 校验分割审核 CSV，生成 A/B/隔离清单 | 只读，写 `outputs/stage3_seg_review/` |
| `build_segmentation_review.py` | 生成分割审核页面；`--page-only` 可只重建页面 | 读 instances，写 HTML |

`build_identity_data_index.py` 已弃用，仅保留提示入口；旧图库路径已于 2026-12-10 删除，不再生成旧索引。

常用命令：

```bash
cd /data1/cow_multiview_new/cow_cross_time_reid
/data1/conda_envs/cow_env/bin/python scripts/audit_v2_data_assets.py
/data1/conda_envs/cow_env/bin/python scripts/v2_migrate_data.py
/data1/conda_envs/cow_env/bin/python scripts/v2_gallery_stats.py
```

## 数据与标注流水线（01–07，7 个）

| 脚本 | 作用 |
|---|---|
| `01_import_frames.py` | 历史抽帧导入并生成清单与校验和 |
| `02_archive_models.py` | 权重复制归档并生成 `models/registry.yaml` |
| `03_check_dataset.py` | 数据集完整性检查（只读） |
| `04_select_annotation.py` | 奶牛标注样本分层抽样 + 预览 |
| `05_build_annotation_workspace.py` | 建立标注工作区（硬链接） |
| `06_check_annotation.py` | 标注 JSON 合规校验 |
| `07_audit_image_quality.py` | 图像质量审计 |

## 环境与初始化工具（3 个）

`00_check_config.py`、`00_check_env.py`、`00_reorganize_project.py`。

## Legacy 历史脚本（50 个，保留不删、不移动）

这些脚本对应 2026-09 至 2026-12 上旬的探索流水线。**50 个中有 36 个引用历史 `outputs/`，25 个引用旧 `data/` 目录（`cow_visual_gallery`、`features`、`reid_v2`、`images`、`ear_tag_evidence`、`manifests` 或 `frames/`），3 个无历史路径引用。** 完整逐脚本用途与依赖见 [legacy/README.md](legacy/README.md)。

> 2026-12-10 已删除 `data/cow_visual_gallery/` 和 `data/reid_v2/gallery_9_26_confirmed/`。依赖这两个目录的 legacy 脚本仅作历史参考，无法再直接运行。

| 组 | 数量 | 脚本 |
|---|---:|---|
| M0 里程碑 | 26 | `m0_01_eartag_test_audit.py` ~ `m0_26_build_identity_bank_v0.py` |
| M1.3 阶段 | 7 | `m1_3_step1_ear_tag_evidence_audit.py`、`m1_3_phase_b/c/c2/c3/d`、`m1_3_expand_925_gallery.py` |
| 9_26 专项 | 7 | `build_926_gallery.py`、`build_926_full_inspection.py`、`build_926_ear_tag_registration.py`、`build_926_confirmed_gallery.py`、`build_926_cross_date_queries.py`、`recover_926_samples.py`、`improve_926_head_binding.py` |
| 图库/身份 | 4 | `build_925_gallery_viewer.py`、`build_gallery_review.py`、`build_identity_adjudication.py`、`review_weak_ids.py` |
| ReID 旧版 | 3 | `train_reid_baseline.py`、`build_reid_v2_dataset.py`、`build_reid_manifests.py` |
| 评估 | 2 | `evaluate_925_expanded_independent.py`、`evaluate_926_cross_date.py` |
| 外部项目脚本 | - | `08_refactor.py` 位于 `cow_ear_tag_detection/scripts/`，不计入本项目 65 个 |

## 约定

- 新增 V2 核心脚本放本目录；历史脚本不再改逻辑，只允许加注释或标记。
- 所有脚本优先从配置/环境变量解析路径，禁止新增硬编码绝对路径。
- 脚本产出一律写入 `outputs/` 或 `data/` 的版本化位置，不覆盖旧版本。
