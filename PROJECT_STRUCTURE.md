# CowCrossTime-ReID 项目结构说明

> ⚠️ **已过时（2026-12-09 快照）**：本文件保留历史对照，不再更新。
> V2 当前结构与口径以 [reports/CROSS_PROJECT_ANALYSIS.md](reports/CROSS_PROJECT_ANALYSIS.md) 为准。
> 身份与图库入口见 [data/identity/README.md](data/identity/README.md) 和 [data/gallery/gallery_manifest.csv](data/gallery/gallery_manifest.csv)。

> 本文件由目录清理任务生成，所有路径均基于实际文件检查（2026-12-09）。
> 目标：明确当前有效版本、历史归档与下一步数据落点，避免新旧版本混用。

---

## 1. 项目目标与技术路线

**目标**：利用奶牛耳标编号建立跨日期身份，并用牛体外观花纹做跨日期 ReID。

**当前技术路线**：

1. 耳标检测 + OCR 读取 4 位 Ear ID（9_25、9_26）；
2. 多帧/多轨迹一致性确认身份，不单凭单帧 OCR 置信度；
3. 用独立牛体检测、牛体分割与牛体跟踪，把耳标唯一关联到牛体；
4. 构建 9_25 / 9_26 牛体视觉图库（原图、牛体裁剪、Mask、Track、证据路径）；
5. 冻结第一版 ResNet50+GeM ReID 模型，做 9_25→9_26 跨日期检索；
6. 对 9_26 关联失败样本做分割改进与头部关联归因；
7. 下一步：构建第二版 ReID 数据集（见第 6 节）。

**重要口径**：

- 9_25 身份库有 **15 个 Ear ID**；第一版 ReID 训练清单实际纳入 **13 个**（0716、0842 因独立 Track 不足未进入训练评估）。
- 9_26 全量耳标候选有 **87 个四位编号**，但这 **不等于 87 头已确认奶牛**；只有 **0696、0699、0770、0795** 与 9_25 的 15 个身份库可靠重合。

---

## 2. 当前正式资产（唯一真源）

| 资产 | 当前路径 | 说明 |
|---|---|---|
| 耳标身份唯一来源（外部） | `/data1/cow_multiview_new/cow_ear_tag_detection/ear_id_candidates/` | 15 个 9_25 确认身份、9_26 候选与审核页；ReID 只读引用 |
| 跨项目身份交接清单 | `cow_ear_tag_detection/ear_id_candidates/shared/identity_registry.{csv,json}` | CSV/JSON 同源生成；ReID 唯一读取入口 |
| 身份锚点（ReID 业务） | `data/identity/9_25/` | 锚点帧、帧清单、`anchor_events.csv`；不再保存耳标参考裁剪副本 |
| 身份注册表（ReID 业务） | `data/identity/registry/` | `identity_registry.csv`、`identity_anchors.csv`（5 个锚点业务表）；确认清单改读耳标项目 |
| 耳标证据索引与全帧 | `data/ear_tag_evidence/9_25/` | `selected_frames.csv`、`full_frames/`（ReID 关联用全帧）；耳标原始裁剪已隔离 |
| 耳标读取接口 | `configs/ear_tag_source.yaml`、`src/ctreid/data/ear_tag_registry.py` | 只读配置与代码，不复制耳标图片 |
| 耳标扩样证据 | `data/ear_tag_evidence/9_25_expanded/` | 扩样帧与原图 |
| 9_25 正式图库（原始） | `data/cow_visual_gallery/9_25/` | 15 个 ID 的原始牛体样本 |
| 9_25 正式图库（扩样） | `data/cow_visual_gallery/9_25_expanded/` | 当前训练/评估使用的 15 ID 扩样图库 |
| 9_25 特征 | `data/features/9_25_expanded/` | 现有特征 1-NN 基线 |
| 耳标检测模型 | `models/ear_tag/eartag_yolov8n.pt` | 当前耳标检测基线 |
| 牛体分割模型 | `external/yolov8s-seg.pt` | 当前脚本实际调用的 COCO cow 分割 |
| 牛体分割备选权重 | `models/cow_segmentation/` | `cow_yolov8s.pt/onnx`、`yolov8s_best.pt/onnx`（历史/备选） |
| 牛体检测模型（外部） | `/data1/cow_multiview_new/cow_multiview_new/models/detector/yolov8s_cow.pt` | 当前脚本实际调用；不在本项目内 |
| 第一版 ReID 模型 | `outputs/09_reid_baseline/best_model.pth` | 冻结权重；同目录含 config/log/report/manifests |
| 第一版跨日期实验 | `outputs/10_cross_date_925_926/` | 9_25→9_26 冻结模型检索结果 |
| 9_26 身份登记（耳标项目） | `cow_ear_tag_detection/ear_id_candidates/9_26/identity_registration/` | 4 个规则确认 ID（0696/0699/0770/0795）的耳标证据页 |
| 9_26 全量耳标检查（耳标项目） | `cow_ear_tag_detection/ear_id_candidates/9_26/full_inspection/` | 510 条耳标轨迹、87 个四位编号的完整浏览页 |
| 9_26 旧图库 | `data/cow_visual_gallery/9_26/` | 43 条 formal + 119 条 uncertain |
| 9_26 改进图库 | `data/cow_visual_gallery/9_26_improved/` | 7 条新增 formal；`metadata_combined.csv` 为旧 43 + 新 7 = 50 条 |
| 9_26 头部关联改进 | `reports/cow_segmentation_improvement/9_26_head_binding/` | 53 帧失败样本归因；27 帧重新关联成功、7 条入新图库 |

---

## 3. 当前目录职责与状态

| 目录 | 职责 | 状态 | 说明 |
|---|---|---|---|
| `configs/` | 当前配置 | active | `project.yaml`、`core/project.yaml`、`models/*.yaml` |
| `src/` | 当前库代码 | active | `ctreid/paths.py` 统一路径入口；`cow_reid/` 数据集与审计 |
| `scripts/` | 当前脚本（按 phase 分目录）与历史脚本 | active + historical | `phase_a_identity/01_build_ear_tag_registration_9_26.py`、`phase_c_association/*_9_26.py`、`phase_e_evaluation/02_evaluate_cross_date_9_26.py` 为当前主线；`m0_*`、`m1_3_*` 已归档到 `archive/disputed_scripts/` |
| `data/identity/` | 身份锚点与只读接口 | active / protected | 不含耳标图片副本；耳标唯一来源在外部项目 |
| `data/ear_tag_evidence/` | ReID 全帧与索引 | active / protected | 耳标原始裁剪已隔离到 `_quarantine_ear_tag_duplicates/` |
| `data/cow_visual_gallery/` | 牛体图库 | active / protected | 9_25、9_25_expanded、9_26、9_26_improved |
| `data/features/` | 特征 | active | 当前 1-NN 基线 |
| `data/manifests/` | 清单/校验 | active | 含 checksums |
| `data/images/` | 抽帧图像 | active (被旧脚本引用) | 6.6G；被历史脚本/标注流程引用，暂不移动 |
| `data/annotations/` | 标注数据 | historical (被旧脚本引用) | 1.1G；被历史脚本引用，暂不移动 |
| `data/raw/videos/` | 原始视频软链接 | active / protected | 指向 `/data1/cow_multiview_new/cow_ear_tag_detection/raw_videos/` |
| `models/` | 模型权重 | active / protected | 禁止删除 |
| `outputs/09_reid_baseline/` | 第一版 ReID | active / protected | 冻结 |
| `outputs/10_cross_date_925_926/` | 跨日期实验 | active / protected | 冻结 |
| `outputs/01_segmentation/` | 9_25 Mask 中间结果 | active (被引用) | 被 9_25 gallery/review 脚本引用，暂不移动 |
| `outputs/02_bindings/` | C2/C3 绑定 | active (被引用) | `C2_archive`/`C3_current`/`*_expanded` 仍被脚本引用，暂不移动 |
| `outputs/03_visual_database/` | Phase D 视觉库 | active (被引用) | 被 9_25 gallery/viewer 脚本引用，暂不移动 |
| `outputs/00_audit`、`step4*`、`m1_3_phase_*` | 旧阶段输出 | historical | 多数为指向 `archive/` 的软链接；空目录为历史占位 |
| `reports/ear_tag_quality/` | 已清空（9_26 页面迁至耳标项目） | archived | 新位置见第 2 节 |
| `reports/cow_segmentation_improvement/` | 9_26 分割改进 | active / protected | 不移动 |
| `reports/gallery_quality/` | 9_25 图库审核 | historical (被引用) | 被 review 脚本引用，暂不移动 |
| `archive/legacy_pipeline/` | 旧流水线 | historical | 已归档 |
| `archive/old_versions/` | 旧版本运行 | historical | 已归档；含 identity_bank_v0、C2/C3 legacy、M1.3 run |
| `archive/project_history/` | 本次新增归档区 | historical | 见第 7 节 |
| `external/` | 第三方模型/代码 | active | `yolov8s-seg.pt` 等 |
| `docs/`、`tests/`、`experiments/`、`annotations/` | 文档/测试/实验模板/早期身份表 | active (被引用) | `annotations/identity_registry.csv` 等仍被历史脚本引用，暂不移动 |

---

## 4. 禁止清理/修改清单

1. `/data1/cow_multiview_new/cow_ear_tag_detection/`（项目外原始数据源，只读）。
2. `data/raw/videos/` 及其软链接目标原始视频。
3. `data/identity/`、`data/ear_tag_evidence/` 中的 ReID 业务证据（锚点帧、全帧、索引）；
   耳标权威证据在 `cow_ear_tag_detection/ear_id_candidates/`。
4. `data/cow_visual_gallery/9_25/`、`9_25_expanded/`、`9_26/`、`9_26_improved/`。
5. `cow_ear_tag_detection/ear_id_candidates/9_26/identity_registration/`、`9_26/full_inspection/`（耳标项目内）。
6. `reports/cow_segmentation_improvement/9_26_head_binding/`。
7. `models/` 下全部模型权重。
8. `outputs/09_reid_baseline/`、`outputs/10_cross_date_925_926/`。

---

## 5. 当前代码与数据对应关系

| 任务 | 脚本 | 输入 | 输出 |
|---|---|---|---|
| 9_26 耳标身份登记 | `scripts/phase_a_identity/01_build_ear_tag_registration_9_26.py` | `cow_ear_tag_detection/candidate_pool/9_26` + 原始 9_26 视频 | `cow_ear_tag_detection/ear_id_candidates/9_26/identity_registration/` |
| 9_26 牛体图库 | `scripts/phase_c_association/01_build_gallery_9_26.py` | 身份登记 metrics + 9_26 视频 + 牛体检测/分割 | `data/cow_visual_gallery/9_26/` |
| 9_26 全量耳标检查 | `scripts/phase_c_association/02_build_full_inspection_9_26.py` | candidate_pool + 图库 metadata | `cow_ear_tag_detection/ear_id_candidates/9_26/full_inspection/` |
| 9_26 头部关联改进 | `scripts/phase_c_association/06_improve_head_binding_9_26.py` | 旧图库 uncertain + 9_26 视频 | `data/cow_visual_gallery/9_26_improved/` + `reports/cow_segmentation_improvement/9_26_head_binding/` |
| 第一版 ReID 训练 | `scripts/phase_d_features/05_train_reid_baseline.py` | `data/cow_visual_gallery/9_25_expanded/` + features | `outputs/09_reid_baseline/` |
| 9_25→9_26 评估 | `scripts/phase_c_association/04_build_cross_date_queries_9_26.py`、`scripts/phase_e_evaluation/02_evaluate_cross_date_9_26.py` | 9_25 图库 + 9_26 证据 | `outputs/10_cross_date_925_926/` |

---

## 6. 下一步：第二版 ReID 数据集建议落点

建议新建（当前尚未创建）：

- 图像与牛体样本：`data/cow_visual_gallery/reid_v2/`
- 训练/验证/测试清单：`data/manifests/reid_v2/`
- 第二版实验输出：`outputs/11_reid_v2/`
- 第二版报告：`reports/reid_v2/`

原则：
- 不覆盖 `outputs/09_reid_baseline/` 与 `outputs/10_cross_date_925_926/`；
- 9_25 与 9_26 样本必须保留 `ear_id`、`cow_track_id`、`ear_track_id`、`frame_idx`、证据路径；
- 9_26 只有身份可靠的样本进入正式训练/评估，uncertain 单独保存；
- 仍禁止把 87 个编号直接当作 87 个身份。

---

## 7. 归档区说明

```
archive/
├── legacy_pipeline/          # 早期 M0/Step4 流水线与分割测试（已归档）
├── old_versions/             # identity_bank_v0、phase_c_legacy、m1_3_run_2026-12-08（已归档）
└── project_history/          # 本次清理新增
    ├── old_outputs/
    │   └── m1_3_phase_c_binding_expanded/   # 302M，未被当前脚本引用
    ├── old_configs/          # 暂空（当前配置均仍被引用，未移动）
    ├── old_scripts/          # 暂空（历史脚本仍被文档/复现流程引用，未移动）
    ├── old_gallery_versions/ # 暂空（旧图库版本已在 archive/old_versions）
    ├── old_reports/
    │   └── project_asset_audit/              # 旧项目资产审计
    └── temporary_files/
        ├── logs/             # 旧 M0/reorg 日志
        ├── pytest_cache/
        └── scripts_pycache/
```

> 说明：`outputs/01_segmentation`、`outputs/02_bindings`、`outputs/03_visual_database`、`reports/gallery_quality`、`data/images`、`data/annotations` 虽然看起来是历史资产，但仍被当前/历史脚本引用，本次**保持原位**，在清理报告中列为“被引用，暂不移动”。

---

## 8. 跨项目数据源与隔离区（2026-12-09）

- 耳标唯一数据源：`/data1/cow_multiview_new/cow_ear_tag_detection/ear_id_candidates/`。
- 跨项目交接清单：`cow_ear_tag_detection/ear_id_candidates/shared/identity_registry.{csv,json}`。
- ReID 只读接口：`configs/ear_tag_source.yaml` + `src/ctreid/data/ear_tag_registry.py`。
- 数据源契约：`reports/project_architecture/data_source_contract.md`。
- 本项目已不再保存 9_26 耳标审核页；9_26 全量检查与身份登记位于耳标项目。
- 9_25 重复耳标证据已隔离到 `data/identity/_quarantine_ear_tag_duplicates/`（308 文件），
  映射见 `reports/project_architecture/migration_mapping.csv`；确认无引用后再决定是否删除。
- 历史迁移脚本 `scripts/00_reorganize_project.py` 仍体现旧的“复制耳标数据”模式，
  已停止使用，不得再运行。
