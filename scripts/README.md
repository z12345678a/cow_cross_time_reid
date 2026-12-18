# scripts/ 脚本索引

> 最后更新：2026-12-14
> 命名规则：`<两位序号>_<动词>_<对象>[_<9_xx>].py`。日期统一写 `9_25` / `9_26` 并放在末尾，序号表示同目录内的建议执行顺序。
> 历史脚本在 `archive/disputed_scripts/`，仅保留追溯，不再维护。

## 目录结构

| 目录 | 阶段 | 脚本数 |
|---|---|---:|
| `phase_a_identity/` | 耳钉身份登记（Ear ID 注册） | 1 |
| `phase_b_segmentation/` | 奶牛实例分割与审核 | 4 |
| `phase_c_association/` | 身份关联与图库建立 | 7 |
| `phase_d_features/` | 特征与 ReID 数据集/训练 | 6 |
| `phase_e_evaluation/` | 检索评估 | 2 |

## Phase A：耳钉身份登记

| 脚本 | 作用 |
|---|---|
| `phase_a_identity/01_build_ear_tag_registration_9_26.py` | 重建 9_26 耳标身份登记证据（多轨迹一致 + 多帧清晰 + 投票） |

## Phase B：奶牛感知

| 脚本 | 作用 |
|---|---|
| `phase_b_segmentation/01_build_segmentation_review.py` | 牛体实例分割 + 耳标关联，生成人工审核页 |
| `phase_b_segmentation/02_build_gallery_review.py` | 图库质量与身份一致性检查 |
| `phase_b_segmentation/03_build_gallery_viewer_9_25.py` | 9_25 图库浏览页 |
| `phase_b_segmentation/04_validate_seg_review_decisions.py` | 校验分割审核 CSV，生成 A/B/隔离清单 |

## Phase C：身份关联与图库

| 脚本 | 作用 |
|---|---|
| `phase_c_association/01_build_gallery_9_26.py` | 9_26 图库构建 |
| `phase_c_association/02_build_full_inspection_9_26.py` | 9_26 全量检查页面 |
| `phase_c_association/03_build_confirmed_gallery_9_26.py` | 人工确认身份的牛体图库构建 |
| `phase_c_association/04_build_cross_date_queries_9_26.py` | 跨日期查询清单 |
| `phase_c_association/05_recover_samples_9_26.py` | 关联失败样本恢复 |
| `phase_c_association/06_improve_head_binding_9_26.py` | 头部绑定改进 |
| `phase_c_association/07_build_identity_adjudication.py` | 弱 ID 人工身份核验材料 |

## Phase D：特征与 ReID

| 脚本 | 作用 |
|---|---|
| `phase_d_features/01_build_reid_v2_dataset.py` | ReID V2 数据集构建 |
| `phase_d_features/02_build_reid_manifests.py` | ReID 清单构建 |
| `phase_d_features/03_migrate_data_v2.py` | 身份三表与图库清单迁移 |
| `phase_d_features/04_run_guard_v2.py` | 运行守卫（哈希、目录摘要、Run 记录） |
| `phase_d_features/05_train_reid_baseline.py` | ReID 基线训练 |
| `phase_d_features/06_train_reid_toy_baseline.py` | Toy baseline 训练 |

## Phase E：评估

| 脚本 | 作用 |
|---|---|
| `phase_e_evaluation/01_evaluate_expanded_9_25.py` | 9_25 扩展图库独立评估 |
| `phase_e_evaluation/02_evaluate_cross_date_9_26.py` | 9_26 跨日期检索评估 |

## 约定

- 脚本间跨文件引用统一用 `importlib` 按路径加载（文件名带数字前缀，不能直接 `import`）。
- 所有脚本优先从配置/环境变量解析路径，禁止新增硬编码绝对路径。
- 脚本产出一律写入 `outputs/` 或 `data/` 的版本化位置，不覆盖旧版本。

常用命令：

```bash
cd /data1/cow_multiview_new/cow_cross_time_reid
/data1/conda_envs/cow_env/bin/python scripts/phase_d_features/03_migrate_data_v2.py
/data1/conda_envs/cow_env/bin/python scripts/phase_b_segmentation/01_build_segmentation_review.py
```
