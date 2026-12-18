# 9_27 数据处理现状审计（只读）

审计日期：2026-12-14
范围：`cow_ear_tag_detection/`、`cow_cross_time_reid/` 中与 9_27 相关的视频、抽帧、数据集、模型、分割、身份与图库资产。
本轮未运行任何模型推理，未修改、移动或删除任何数据。

## 一、结论

- **9_27 只有“原料 + 检测训练数据”，还没有进入身份登记流水线。**
- 已有：原始视频、709 张抽帧、耳标检测训练集标注（709 张，其中 125 张有耳标）、耳标检测权重、牛体检测/分割权重。
- 缺失：`candidate_pool/9_27`、OCR 结果、人工审核页与决策、`ear_id_candidates/9_27`、9_27 分割结果、9_27 身份观测、9_27 图库样本。
- 因此 9_27 需要从**阶段 1（耳标检测 + OCR + 人工确认）**开始，不能直接进入分割或图库。
- 现有流水线以 9_25/9_26 为主硬编码；`03_run_pipeline_track_ocr.py` 已支持 `--videos 9_27`，其余审核/注册/图库脚本需要少量日期参数化。

## 二、已有数据与准确路径

### 1. 原始视频

| 项 | 路径 / 值 |
|---|---|
| 视频 | `cow_ear_tag_detection/raw_videos/9_27.mp4`（1.2G） |
| 配置 | `cow_cross_time_reid/configs/datasets/cows_2026.yaml`：`frames: 88726`，`duration_s: 3563.043`，`split: train` |

### 2. 抽帧

| 项 | 路径 / 数量 |
|---|---|
| 耳标项目抽帧 | `cow_ear_tag_detection/frames/9_27/`，709 张，1.2G |
| ReID 项目同名帧 | `cow_cross_time_reid/data/images/9_27/`，709 张（独立副本，非硬链接） |
| 抽样间隔 | 每 125 帧一张（`frame_000125.jpg`、`frame_000250.jpg` …），约 5 秒一帧 |
| 分辨率 | 2560×1440 |
| 清单 | `data/manifests/images_manifest.csv` 709 行；`data/manifests/frames_audit.csv` 709 行；`split=train` |

### 3. 耳标检测训练数据（已包含 9_27）

| 项 | 路径 / 数量 |
|---|---|
| 数据集 | `cow_ear_tag_detection/datasets/ear_tag_v1/`（train 2778 张） |
| 9_27 图片 | `images/train/9_27_frame_*.jpg`，709 张 |
| 9_27 标签 | `labels/train/9_27_frame_*.txt`，709 个，其中 **125 个有耳标框，584 个为空标签（负样本）** |
| 划分 | `data.yaml`：train 含 `9_27`，val 为 `9_29` |

说明：9_27 已参与 YOLOv8n 耳标检测器训练，但**只有检测框，没有 OCR 数字、没有身份确认**，不能等同于身份登记已完成。

### 4. 模型权重

| 用途 | 路径 |
|---|---|
| 耳标检测（流水线默认） | `cow_ear_tag_detection/runs/detect/runs/ear_tag_v1/yolov8n_1920_b4/weights/best.pt`（6.2M） |
| 耳标检测（ReID 侧副本） | `cow_cross_time_reid/models/ear_tag/eartag_yolov8n.pt`（6.2M，配置 `configs/models/eartag_det.yaml`） |
| 牛体实例分割 | `cow_cross_time_reid/external/yolov8s-seg.pt`（23M，COCO class 19 cow） |
| 牛体检测 | `cow_cross_time_reid/models/cow_segmentation/{cow_yolov8s.pt, yolov8s_best.pt}` |

### 5. 已有流程模板（仅 9_25 / 9_26）

| 资产 | 路径 | 是否有 9_27 |
|---|---|---|
| OCR 候选池 | `cow_ear_tag_detection/candidate_pool/{9_25,9_26}/track_*/ocr_results.json`（179 / 510 个 track） | 无 `9_27` |
| 人工审核页 | `cow_ear_tag_detection/ear_id_candidates/identity_review/{9_25,9_26}/` | 无 |
| 审核决策 | `ear_id_candidates/identity_review/decisions/ear_tag_review_{925,926}_decisions.csv` | 无 |
| 确认身份 | `ear_id_candidates/{9_25,9_26}/confirmed_ear_ids.csv` | 无 |
| 共享注册表 | `ear_id_candidates/shared/identity_registry.csv`（62 条） | 无 9_27 行 |
| 全量身份清单 | `ear_id_candidates/all_ear_id_manifest.csv` | 无 9_27 |
| 分割审核 | `cow_cross_time_reid/outputs/stage3_seg_review/{9_25,9_26}/` | 无 |
| 耳钉证据 | `data/ear_tag_evidence/{9_25,9_25_expanded}/` | 无 |
| 身份观测 | `data/identity/identity_observations.csv` | 0 条 2025-09-27 |
| 图库 | `data/gallery/gallery_manifest.csv` | 0 条 2025-09-27 |
| ReID V2 清单 | `data/reid_v2/manifests/*.csv` | 0 条 9_27 |
| 按 Ear ID 图库 | `data/identity_gallery/<EarID>/` | 无 9_27 日期层 |

## 三、阶段完成度

| 阶段 | 状态 | 说明 |
|---|---|---|
| 0. 原始视频 / 抽帧 | **已完成** | 视频与 709 帧齐备，清单可追溯 |
| 1. 耳标检测 | **数据已标注，推理未做** | 9_27 已参与检测器训练；但未对 9_27 跑 track + OCR 流水线 |
| 1b. OCR | **未开始** | 无 `candidate_pool/9_27` |
| 1c. 人工身份确认 | **未开始** | 无 9_27 审核页、无决策、无 confirmed IDs |
| 2. 牛体实例分割 | **未开始** | 无 9_27 的 stage3 分割与审核 |
| 3. Ear ID ↔ 牛体关联 | **未开始** | 无 9_27 绑定记录 |
| 4. 图库 / 观测 | **未开始** | gallery、identity、reid_v2 均无 9_27 |
| 5. 可视化审核 | **未开始** | 仅有通用查看器，无 9_27 数据 |

## 四、可复用脚本与配置

### A. 可直接复用（已支持 9_27）

| 脚本 | 依据 |
|---|---|
| `cow_ear_tag_detection/scripts/03_run_pipeline_track_ocr.py` | `DEFAULT_VIDEOS` 已含 `9_27`（L68）；`--videos 9_27` 可直接指定（L558）；输出 `candidate_pool/9_27/track_*` |
| `cow_ear_tag_detection/scripts/01_check_data.py` | `TRAIN_VIDEOS` 含 `9_27`（L23） |
| `cow_ear_tag_detection/scripts/02_build_dataset.py` | `TRAIN_VIDEOS` 含 `9_27`（L24） |
| `cow_ear_tag_detection/scripts/05_refactor_merge_tracks.py` | `--video` / `--out` 参数化（L674–675），可指向 9_27 |
| `cow_ear_tag_detection/scripts/13_pseudo_label_tracks.py` | `--frames --output --model --conf --imgsz` 全参数化 |
| `configs/models/eartag_det.yaml` | 权重路径已就绪，不区分日期 |

### B. 需要小改（加日期枚举/参数）

| 脚本 | 改动点 |
|---|---|
| `cow_ear_tag_detection/scripts/07_build_identity_review_ui.py` | `--date` 的 `choices` 仅 `9_25/9_26`（L91），需加 `9_27`；输出目录按日期命名 |
| `cow_ear_tag_detection/scripts/08_validate_identity_review_decisions.py` | 硬编码 `ear_id_candidates/9_25` 与 `candidate_pool/9_25`（L24–26），需参数化 |
| `cow_cross_time_reid/scripts/phase_b_segmentation/01_build_segmentation_review.py` | `DEC_FILES` 固定 9_25/9_26（L38–39），`--dates` 默认 `9_25,9_26`（L174），需加 9_27 |
| `cow_cross_time_reid/scripts/phase_a_identity/01_build_ear_tag_registration_9_26.py` | `VIDEO/CAND/EID_DIR` 固定 9_26（L40–42），复制为 9_27 版或参数化 |
| `cow_cross_time_reid/scripts/phase_c_association/03_build_confirmed_gallery_9_26.py` | `VIDEO/OUT/DATE` 固定 9_26（L36–42），需参数化 |

### C. 需要较大改或重写（9_25/9_26 专用逻辑）

| 脚本 | 原因 |
|---|---|
| `cow_ear_tag_detection/scripts/06_build_review_panel.py` | 固定 `candidate_pool/9_25`（L15–16） |
| `cow_ear_tag_detection/scripts/09_gen_confirmed_manifest.py` | 固定 `candidate_pool/9_25`（L22），且为 9_25 权威清单逻辑 |
| `cow_ear_tag_detection/scripts/10_reextract_candidates_9_26.py` | 固定 9_26 视频与候选池（L13–14） |
| `cow_ear_tag_detection/scripts/11_build_root_gallery_9_26.py` | 固定 9_26 视频、候选池、confirmed IDs（L22–25） |
| `cow_ear_tag_detection/scripts/12_run_ear_tag_9_26.py` | 固定 9_26 视频、输出、日志（L14–16） |
| `cow_cross_time_reid/scripts/phase_c_association/04_build_cross_date_queries_9_26.py` | 固定 `raw_videos/9_26.mp4` 与 `candidate_pool/9_26`（L36–37） |
| `cow_cross_time_reid/scripts/phase_b_segmentation/02_build_gallery_review.py`、`03_build_gallery_viewer_9_25.py` | 路径固定 `cow_visual_gallery/9_25`（历史浏览层） |
| `cow_cross_time_reid/scripts/phase_d_features/01_build_reid_v2_dataset.py` | 写死 9_25/9_26 图库目录（L43–47），加入 9_27 需扩展数据源 |
| `cow_cross_time_reid/scripts/phase_e_evaluation/01/02_*` | 固定 9_25/9_26 交叉日期评估 |

## 五、需要新生成的产物

```text
cow_ear_tag_detection/
├── candidate_pool/9_27/
│   ├── track_<id>/best_frame.jpg
│   ├── track_<id>/top_frames/
│   └── track_<id>/ocr_results.json
├── ear_id_candidates/identity_review/9_27/index.html
├── ear_id_candidates/identity_review/decisions/ear_tag_review_927_decisions.csv
├── ear_id_candidates/9_27/summary.json
├── ear_id_candidates/9_27/confirmed_ear_ids.csv
└── ear_id_candidates/shared/identity_registry.csv   # 人工确认后追加 9_27 行

cow_cross_time_reid/
├── outputs/stage3_seg_review/9_27/                    # 分割全帧、Mask、裁剪、审核页
├── outputs/stage3_seg_review/decisions/…927…           # 分割人工决策
├── data/ear_tag_evidence/9_27/                        # 耳钉证据（选中帧、耳标裁剪）
├── data/gallery/gallery_manifest.csv                  # 追加 9_27 合格/剔除样本
├── data/identity/identity_observations.csv            # 追加 9_27 observation
└── data/reid_v2/manifests/*.csv                       # 按需追加 9_27
```

**图库落位建议（重要）**：
9_27 先进入 **日期隔离的暂存区**，不要直接写入 `data/identity_gallery/<EarID>/crops/9_27/`。建议：

```text
data/identity_gallery/_incoming/9_27/<EarID>/{crops,masks,manifest.csv}
```

只有经过 9_27 独立审核 + 跨日期身份裁定（`04/07_build_identity_adjudication` 流程）后，才把样本提升到对应 `<EarID>/crops/9_27/`。这与“同号不等于同一头牛”的原则一致，也避免浏览层把未确认身份视觉合并。

## 六、预计处理顺序

| 步骤 | 操作 | 输入 → 输出 |
|---|---|---|
| 1 | 跑 `03_run_pipeline_track_ocr.py --videos 9_27` | `raw_videos/9_27.mp4` → `candidate_pool/9_27/`（含 OCR） |
| 2 | 扩展 `07_build_identity_review_ui.py --date 9_27` 并人工确认 | `candidate_pool/9_27` → `identity_review/9_27/` + decisions |
| 3 | 校验决策并生成 9_27 confirmed IDs | decisions → `ear_id_candidates/9_27/` |
| 4 | 复制/参数化 `phase_a` 注册脚本，做 9_27 耳标证据重建 | OCR + 视频 → `data/ear_tag_evidence/9_27/` |
| 5 | 扩展 `01_build_segmentation_review.py --dates 9_27`，人工审核分割 | 9_27 confirmed → `outputs/stage3_seg_review/9_27/` |
| 6 | 参数化 `03_build_confirmed_gallery_9_26.py` → 9_27 版 | 分割审核 → 日期隔离的 9_27 样本清单 |
| 7 | 生成 `_incoming/9_27` 浏览层，人工检查 | 暂存图库 → 可视化页 |
| 8 | 跨日期身份裁定后再提升到 `identity_gallery/<EarID>/` | 暂存 → 正式图库（需人工确认） |
| 9 | 更新 `identity_registry.csv` 与 `identity_observations.csv` | 仅在人工确认后追加 |

## 七、风险与注意事项

1. **检测器已见过 9_27**：709 张中 125 张有耳标框，检测召回预计不差；但 OCR 与身份确认完全是空白，不能把“检测到”当作“身份已登记”。
2. **抽帧密度**：现有 709 帧为每 125 帧一张；OCR 流水线直接在视频上按 stride=10 跟踪，不依赖这 709 帧，因此耳标短暂出现也能被捕获。审核用的耳标裁剪应来自视频原始帧，而不是 709 张稀疏帧。
3. **不要继承 9_25/9_26 编号结论**：9_27 若出现相同编号，只能先作为 9_27 的日期级身份，跨日期关系保持 UNKNOWN。
4. **不要直接写正式图库**：先进入 `_incoming/9_27`，避免浏览层误认为同一头牛。
5. **不要重复劳动**：无需重训耳标检测器；无需重建 9_27 抽帧与检测数据集。
6. **人工审核记录不可改**：9_25/9_26 的 decisions 与身份表保持只读；9_27 只新增自己的记录。

## 八、审计动作说明

- 本轮仅执行目录与清单读取、CSV 计数、脚本参数检查；
- 未运行 YOLO/OCR/分割推理；
- 未修改 `data/`、身份三表、审核决策、模型权重；
- 未生成 9_27 图库或身份记录。
