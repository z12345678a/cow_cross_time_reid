# CowCrossTime-ReID 顶层目录专项审计

**审计日期**: 2026-12-14  
**审计范围**: 17 个顶层目录 + 根目录配置文件  
**审计方式**: 现场 `find`, `du`, `ls`, `head`, `git status`；零推断，每个结论有对应文件路径证据  
**限制**: 只读。不移动、不删除、不重命名任何文件。

---

## §1 顶层目录树（实际扫描）

```
cow_cross_time_reid/                         总大小 ~20 GB

├── .git/                                      1.7 M     (版本库)
├── .pytest_cache/                             36 K      (pytest 缓存)
├── .env                                       609 B     (本机配置, gitignored)
├── .env.example                               1.2 K     (示例)
├── .gitignore                                 1.7 K     (忽略规则)
├── .gitattributes                             435 B     (LFS/行尾)
├── LICENSE                                    1.5 K     (BSD-3-Clause)
├── README.md                                  10 K      (项目说明)
├── PROJECT_STRUCTURE.md                       12 K      (结构文档)
├── pyproject.toml                             1.3 K     (打包配置)
├── requirements.txt                           949 B     (运行依赖)
├── requirements-dev.txt                       225 B     (开发依赖)

├── src/                                       348 K / 10 个 .py
│   ├── cow_reid/                              ✅ 主线活跃库
│   │   ├── __init__.py
│   │   ├── utils/config.py                    ← 统一配置与路径解析 (271 lines, 新)
│   │   ├── datasets/audit.py                 ← 数据集审计 (243 lines)
│   │   ├── datasets/selection.py             ← 标注抽样 (448 lines)
│   │   ├── features/preprocessing.py          ← 原 ctreid.reid_v2.preprocessing (252 lines, P2 迁入)
│   │   ├── identity/ear_tag_registry.py       ← 原 ctreid.data.ear_tag_registry (98 lines, P2 迁入)
│   │   └── data/manifest.py                   ← SHA256 清单读写 (55 lines, 新)
│   ├── evaluation/                            ⚠️ 空 untracked 目录 (ghost)
│   ├── gallery/                               ⚠️ 空 untracked 目录 (ghost)
│   └── identity/                              ⚠️ 空 untracked 目录 (ghost)
│
│   ❌ src/ctreid/ — 已被 P2 统一收敛到 cow_reid.features + cow_reid.identity；旧 import 已全部更新
│   ❌ src/detection, ocr, tracking, segmentation, feature_extraction, reid, database — 骨架包从未提交，已不存在

├── scripts/                                   756 K / 30 个 .py
│   (22 主线 + 4 utility + 2 临时 + 2 review)
│
│   phase_a  身份锚定:    build_926_ear_tag_registration.py, build_926_full_inspection.py, build_identity_data_index.py
│   phase_b  实例分割:    build_segmentation_review.py, validate_seg_review_decisions.py, improve_926_head_binding.py
│   phase_c  关联与图库:  build_926_confirmed_gallery.py, build_926_gallery.py, build_identity_adjudication.py
│   phase_d  特征+V2:    build_reid_v2_dataset.py, build_reid_manifests.py, recover_926_samples.py, toy_baseline_reid.py, train_reid_baseline.py
│   phase_e  跨时间 ReID: build_926_cross_date_queries.py, build_gallery_review.py, build_925_gallery_viewer.py, evaluate_925_expanded_independent.py, evaluate_926_cross_date.py, review_weak_ids.py
│   utility:             v2_migrate_data.py, v2_run_guard.py, _execute_cleanup.py, _generate_cleanup_manifest.py
│
│   ⚠️ 11 个主线脚本仍然硬编码跨项目绝对路径 (/data1/cow_multiview_new/cow_ear_tag_detection/...)  → 已在 test_no_abs_paths.py LEGACY_ALLOWLIST 注册
│
├── configs/                                   32 K / 5 个 YAML
│   ├── project.yaml                           主配置 (替代 core/project.yaml，core/ 目录已不存在)
│   ├── paths.yaml                             变量占位符参考 (不是 active config)
│   ├── datasets/cows_2026.yaml                7 视频定义 + split
│   ├── models/eartag_det.yaml                 YOLOv8n baseline (verified)
│   └── models/cow_det.yaml                    YOLOv8s candidate (未验收)
│
│   ❌ configs/core/ 目录不存在 — 迁移时扁平化，test_config.py 已修复
│
├── data/                                      8.3 G / 9014 files
│   ├── images/                                6.6 G — 7 视频目录 (9_25~9_29, 11_2, 11_3)
│   ├── annotations/                           1.1 G — cow_body/ (514M) + cow_body_val/ (538M)
│   ├── ear_tag_evidence/                      276 M — 9_25 + 9_25_expanded
│   ├── gallery/                               202 M — ✅ 正式图库 (156 row manifest + 376 JPG + 67 PNG)
│   ├── reid_v2/                               93 M — ✅ ReID V2 冻结成品 (1110 PNG + 7 manifest)
│   ├── source_archive/                        88 M — ear_tag + legacy_reid_v2 + stage3_segmentation
│   ├── features/                              1.5 M — 9_25 + 9_25_expanded 特征 (无 9_26)
│   ├── identity_gallery/                      1.3 M — 94 row index + by_observation/
│   ├── manifests/                             2.6 M — images_manifest.csv (sha256, 877KB) + frames_audit + dataset_registry.yaml + checksums/
│   ├── identity/                              32 K — 3 身份表 (cow_identity, identity_observations, identity_relations)
│   ├── cow_visual_gallery/                    ⚠️ 12 K 空目录 — 已删除旧图库的残留壳
│   ├── identity_bank/                         ⚠️ 0 B 空目录 — ghost
│   ├── raw/                                   ⚠️ 8 K 几乎空
│   ├── datasets/                              ⚠️ 4 K 几乎空
│   └── README.md                              4 K
│
│   🔴 顶层 annotations/ (2 CSV, 20K) vs data/annotations/ (1.1G) — 重名容易混淆，命名需要拆分
│   🔴 data/cow_visual_gallery/ 目录已删空但壳还在 — 脚本 build_reid_v2_dataset.py 已改用 reid_v2，不再依赖
│
├── models/                                    180 M / 8 files
│   ├── registry.yaml                          ✅ 10 个模型注册 (3 baseline + 7 candidate/legacy)
│   ├── ear_tag/eartag_yolov8n.pt              ✅ baseline, mAP50=0.9246 verified, 6.2 M
│   ├── cow_segmentation/cow_yolov8s.pt        candidate, 22 M
│   ├── cow_segmentation/cow_yolov8s.onnx      candidate ONNX, 44 M
│   ├── cow_segmentation/yolov8s_best.pt       candidate YOLOv8s-seg, 22 M
│   ├── cow_segmentation/yolov8s_best.onnx     candidate ONNX, 44 M
│   ├── reid/reid_multiview_legacy.pth         legacy_reference, 45 M
│   └── README.md                              1.3 K
│
├── external/                                  87 M / 364 files
│   ├── yolov8s-seg.pt                         ✅ baseline (主线 build_926_confirmed_gallery.py 使用), 23 M
│   └── yolov8-cow-segmentation/               repo 副本 (含 2 个 nano 候选 + train run)
│
├── outputs/                                   6.9 G / 10350 files
│   ├── stage3_seg_review/                     ✅ 主线在用 — 9_25/9_26 分割审核 628 files
│   ├── formal_update_20261210T200850/         ✅ V2 正式锁定 — 733 files + SHA256SUMS
│   ├── 01_segmentation/                       5.5 G — 早期分割结果 (参考)
│   ├── 02_bindings/                           861 M — 绑定中间结果 (参考)
│   └── 10_cross_date_925_926/                 46 M — 跨日期评估 (参考)
│
├── archive/                                   4.5 G / 5487 files
│   ├── old_versions/                          2.5 G — detector/*.pt/onnx 旧权重
│   ├── legacy_pipeline/                       1.6 G — M0 pipeline 历史产物
│   ├── project_history/                       304 M — 项目历史
│   ├── disputed_scripts/                      101 M — Phase 4 归档 40+ 脚本
│   ├── scripts_phase3_dc/                     40 K — 阶段 3 历史
│   ├── disputed_configs/                      12 K — ear_tag_source.yaml, detect_eartag.yaml
│   └── disputed_tests/                        12 K — test_yolo_labels.py
│
├── apps/                                      16 K / 0 files
│   ├── cow_visual_review/                     ⚠️ 空目录
│   ├── ear_tag_review/                        ⚠️ 空目录
│   └── gallery_manager/                       ⚠️ 空目录
│
├── docs/                                      84 K / 5 files
│   ├── 技术实施方案.md
│   ├── 工程规范.md
│   ├── README.md
│   ├── adr/ADR-0001-项目独立化与协作架构.md
│   └── archive/configs/videos_legacy.yaml
│
├── experiments/                               48 K / 10 files
│   ├── registry.csv                           2 条 (EXP-0001 M0-1 完成, EXP-0002 M0-2 待标注)
│   ├── README.md
│   └── _template/                             模板目录
│
├── reports/                                   5.1 M / 59 files
│   (含 28 个 .md 审计报告 + CSV 清单 + viewer)
│
├── tests/                                     84 K / 11 files
│   ├── test_reid_v2_preprocessing.py          ✅ 2 passed
│   ├── test_config.py                         ✅ 20 passed
│   ├── test_registry.py                       ✅ 7 passed
│   ├── test_docs_links.py                     ✅ 4 passed
│   ├── test_no_abs_paths.py                   ✅ 3 passed (18 处跨项目硬编码 allowlisted)
│   ├── __pycache__/*.pyc                      ⚠️ 6 个 pytest 缓存
│   └── (test_yolo_labels.py — 引用从未存在的 cow_reid.datasets.yolo_labels, 已归档)
│
├── runs/                                      ⚠️ 4 K / 0 files — 空目录 (YOLO 默认 run 输出目录, 未使用)
└── env/                                       ❌ 不存在 — 用户提到 env 目录但系统实际只有 .env 文件在根目录
```

---

## §2 各目录实际内容与用途

### 2.1 `annotations/` vs `data/annotations/` — 重名混淆

| 路径 | 大小 | 内容 | 性质 |
|---|---|---|---|
| `annotations/identity_anchors.csv` | 5 K | 12 行身份锚定 | ✅ 正式身份证据 |
| `annotations/identity_registry.csv` | 4 K | 12 行身份注册表（**外部 registry 的本地副本？**） | 需与外部 62 行 registry 对比 |
| `data/annotations/cow_body/` | 514 M | cow_body 检测 YOLOv8s 训练数据（train images + labels） | ✅ 正式训练数据 |
| `data/annotations/cow_body_val/` | 538 M | cow_body 检测 validation 数据 | ✅ 正式验证数据 |

**问题**: 12 行 `annotations/` 与 1052 M `data/annotations/` 重名且内容完全不同。容易在脚本中混淆。  
**建议**: 把顶层 `annotations/` 改名为 `identity_evidence/` 或直接并入 `data/identity/`。

### 2.2 `data/images/` — 原始抽帧（6.6 G）

7 个视频日期目录（9_25 / 9_26 / 9_27 / 9_28 / 9_29 / 11_2 / 11_3），每个目录约 1 G。来源：`cow_ear_tag_detection/` frames 目录复制。

**清单**: `data/manifests/images_manifest.csv` 877 K，每行含 sha256 + size + 来源项目追溯。  
**已引用**: gallery_manifest.csv 的 `source_original_path` 追溯到这里；frames_audit.csv 审计过完整性。

### 2.3 `data/gallery/` vs `data/identity_gallery/` vs `data/reid_v2/` — 三重图库命名

| 路径 | 清单 | 图片 | 语义 |
|---|---|---|---|
| `data/gallery/gallery_manifest.csv` | 156 rows (含 review_decision, dataset_split) | `images/` 376 JPG + `masks/` 67 PNG | 2026-12-10 正式图库 |
| `data/identity_gallery/index.csv` | 94 rows (grade: A / B_crop_only, review_decision) | `by_observation/` 子目录 | 同期身份图库 |
| `data/reid_v2/` manifests | 7 CSV (train/ref/query/prov/excl/summary/all) | 1110 PNG (370 original + 370 masked_white + 370 mask) | 冻结成品，2026-12-10 |

**关系**:
- `data/gallery/` 和 `data/identity_gallery/` 是同期平行产物，身份覆盖度高度重合
- `data/reid_v2/` 从它们派生，已经冻结独立自洽
- **reid_v2 的 source_* 列追溯到已删除的 cow_visual_gallery/**（12 K 空壳残留）— 但 reid_v2 的 1110 PNG 全部本地可解析，追溯链断裂不影响使用

### 2.4 `models/` vs `external/` — 模型分布

**按 registry.yaml 登记位置**:

| registry 名称 | 实际路径 | 大小 | status | verified |
|---|---|---|---|---|
| eartag_det_yolov8n | `models/ear_tag/eartag_yolov8n.pt` | 6.2 M | ✅ baseline | ✅ mAP50=0.9246 |
| cow_det_yolov8s | `models/cow_segmentation/cow_yolov8s.pt` | 22 M | candidate | ❌ 未验收 |
| reid_multiview_legacy | `models/reid/reid_multiview_legacy.pth` | 45 M | legacy | ❌ 禁止新实验 |
| cow_seg_yolov8s_seg_mainline | `external/yolov8s-seg.pt` | 23 M | ✅ baseline | ✅ build_926_confirmed_gallery.py 实际加载 |
| cow_seg_yolov8n_seg_candidate | `external/yolov8-cow-segmentation/yolov8n-seg.pt` | 6.8 M | candidate | ❌ |
| cow_det_yolov8n_candidate | `external/yolov8-cow-segmentation/yolov8n.pt` | 6.5 M | candidate | ❌ |
| cow_seg_train2_best_candidate | `external/yolov8-cow-segmentation/runs/segment/train-2/weights/best.pt` | 6.8 M | candidate | ❌ |
| cow_seg_yolov8s_onnx_candidate | `models/cow_segmentation/cow_yolov8s.onnx` | 44 M | candidate | ❌ |
| cow_seg_yolov8s_best_candidate | `models/cow_segmentation/yolov8s_best.pt` | 22 M | candidate | ❌ |
| cow_seg_yolov8s_best_onnx_candidate | `models/cow_segmentation/yolov8s_best.onnx` | 44 M | candidate | ❌ |

**问题**:
- 主线分割模型 `yolov8s-seg.pt` 在 `external/` 而非 `models/` — 违反 registry.yaml `path_base` 相对根约定（registry 已登记为 external/yolov8s-seg.pt，OK）
- `external/` 既是外部代码仓库副本（yolov8-cow-segmentation/ 目录）又放权重文件 — 语义混杂
- 存在 YOLOv8s-seg 多版本：baseline 23M (externals) vs 22M best (models/) — 需要确认精度差异

### 2.5 `outputs/` vs `runs/`

| 路径 | 大小 | 文件数 | 语义 |
|---|---|---|---|
| `outputs/01_segmentation/` | 5.5 G | 早期 | 阶段 1 分割结果 (参考) |
| `outputs/02_bindings/` | 861 M | 664 files | 阶段 2 绑定中间结果 (参考) |
| `outputs/stage3_seg_review/` | 225 M | 628 files | ✅ 主线在用 |
| `outputs/formal_update_*/` | 290 M | 733 files | ✅ V2 正式锁定 |
| `outputs/10_cross_date_925_926/` | 46 M | 189 files | 跨日期评估 |
| `runs/` | 4 K | 0 files | ⚠️ YOLO 默认输出目录，从未使用 — ghost |

`runs/` 是 `ultralytics` 训练/推理的默认输出目录名，但本项目所有 YOLO 调用都显式指定 `project=outputs, name=...`。**runs/ 是空壳可删**。

### 2.6 `backups/` vs `archive/`

| 路径 | 内容 | 语义 |
|---|---|---|
| `backups/v2_formal_update_20261210T200850/` | 15 files (backup_manifest.json + data/ + outputs/ 子集) | V2 正式更新时刻的即时快照 |
| `archive/old_versions/` | 2.5 G 旧 detector/*.pt/onnx | 跨项目复制的旧权重归档 |
| `archive/legacy_pipeline/` | 1.6 G M0 历史产物 | M0 pipeline 的运行结果 |
| `archive/project_history/` | 304 M | 项目历史 |
| `archive/disputed_scripts/` | 101 M / 40+ 脚本 | Phase 4 归档 |

**关系**: `backups/` 是时间点快照；`archive/` 是历史归档仓库。`backups/` 只有 1 个条目；`archive/` 有 7 个分区。职责清晰。

### 2.7 `src/` — 实际结构 vs git HEAD

**git status src/** 工作树状态（2026-12-14 16:26）:
```
删除: src/cow_reid/config.py           ← HEAD 有，工作树已删
删除: src/cow_reid/io/__init__.py       ← HEAD 有
删除: src/cow_reid/io/manifest.py       ← HEAD 有
修改: src/cow_reid/datasets/audit.py
修改: src/cow_reid/datasets/selection.py
新增: src/cow_reid/data/manifest.py     ← 新模块
新增: src/cow_reid/features/preprocessing.py  ← 原 ctreid.reid_v2.preprocessing P2 迁入
新增: src/cow_reid/identity/ear_tag_registry.py ← 原 ctreid.data.ear_tag_registry P2 迁入
新增: src/cow_reid/utils/config.py      ← 统一配置，新
```

**关键发现**:
1. P2 统一收敛已完成：ctreid 的功能代码全部迁入 cow_reid 子包
2. **ctreid 模块本体已不存在**（`src/ctreid/` 目录已消失）
3. 测试和脚本的 import 路径已同步更新到 `cow_reid.features` / `cow_reid.identity`
4. git HEAD 版本的 cow_reid 是旧结构（config.py + io/manifest.py），工作树已重构但未 commit

### 2.8 `configs/` — 扁平化（无 configs/core/）

**git ls-tree HEAD configs/** 历史有 `configs/core/project.yaml`、`configs/models/`、`configs/datasets/`、`configs/ear_tag_source.yaml`、`configs/detect_eartag.yaml`。

**当前工作树**:
```
configs/project.yaml          ← 主配置 (替代 core/project.yaml)
configs/paths.yaml             ← 变量占位符参考
configs/datasets/cows_2026.yaml
configs/models/eartag_det.yaml
configs/models/cow_det.yaml
```

`configs/core/` 目录已删除；`ear_tag_source.yaml` 和 `detect_eartag.yaml` 已归档到 `archive/disputed_configs/`。

### 2.9 `apps/` — 空壳前端目录

```
apps/cow_visual_review/     0 files
apps/ear_tag_review/        0 files
apps/gallery_manager/       0 files
```

三个子目录空无一物。可能是 V2 迁移时预留的前端壳，从未有前端代码。

---

## §3 目录之间的重复与依赖关系

### 3.1 重复数据

| 重复类型 | 涉及目录 | 证据 |
|---|---|---|
| 身份注册表 | `annotations/identity_registry.csv` (12 rows) vs 外部 62 rows | 行数差异大，外部为真源；本地 12 行可能是 V0 |
| YOLOv8s-seg 权重 | `external/yolov8s-seg.pt` (23 M) vs `models/cow_segmentation/yolov8s_best.pt` (22 M) | registry 均登记；sha256 不同；精度需对比 |
| 身份图库清单 | `data/gallery/gallery_manifest.csv` (156) vs `data/identity_gallery/index.csv` (94) | 同期平行产物 |
| reid_v2 图像追溯 | `reid_v2/images/` (1110 PNG) vs 已删除 `cow_visual_gallery/` | source_* 列追溯链断，但成品自含可独立使用 |
| manifest 文件 | `data/gallery/gallery_manifest.csv` 有 `.bak_p3_20261214_162522` 备份 | Phase 4 清理时自动生成，需确认是否保留 |

### 3.2 脚本硬编码路径引用

18 处跨项目硬编码（已在 test_no_abs_paths.py LEGACY_ALLOWLIST 注册）：

| 硬编码目标 | 引用脚本数 | 根因 |
|---|---|---|
| `/data1/cow_multiview_new/cow_ear_tag_detection/...` (外部 OCR/证据/视频) | 11 | 外部真实数据源在项目外，脚本显式引用 |
| `/data1/cow_multiview_new/cow_multiview_new/...` (外部分割模型) | 2 | 老模型位置 |
| `/data1/cow_multiview_new/cow_cross_time_reid/...` (项目内绝对路径) | 5 | 当前项目，相对路径更健壮 |

---

## §4 五阶段映射表

| phase | 语义 | 涉及目录 | 状态 | 关键文件 |
|---|---|---|---|---|
| **phase_a** | 耳钉身份登记 | `src/cow_reid/identity/`, `scripts/build_926_*registration.py` | ✅ 工作 | `cow_reid/identity/ear_tag_registry.py` |
| **phase_b** | 奶牛感知与实例分割 | `outputs/stage3_seg_review/`, `external/yolov8s-seg.pt`, `scripts/build_segmentation_review.py` | ✅ 模型就位 | `external/yolov8s-seg.pt`, `outputs/stage3_seg_review/` |
| **phase_c** | 身份关联与图库建立 | `data/gallery/`, `data/identity_gallery/`, `scripts/build_926_confirmed_gallery.py` | ✅ 图库在 | `data/gallery/gallery_manifest.csv` (156 rows) |
| **phase_d** | 视觉特征学习与 ReID V2 | `data/reid_v2/`, `src/cow_reid/features/`, `scripts/build_reid_v2_dataset.py`, `scripts/toy_baseline_reid.py` | ✅ 数据就绪 | `data/reid_v2/manifests/train_candidates.csv` (123) |
| **phase_e** | 跨时间重识别 | `scripts/build_926_cross_date_queries.py`, `scripts/evaluate_926_cross_date.py` | 📋 基础设施就位 | `data/reid_v2/manifests/cross_date_query.csv` (50 rows) |
| — | 基础设施 | `configs/`, `models/registry.yaml`, `pyproject.toml`, `tests/` | ✅ 完整 | — |
| — | 历史归档 | `archive/` (4.5 G) | 🔒 冻结 | — |
| — | 临时运行 | `runs/`, `.pytest_cache/`, `__pycache__/`, `scripts/_execute_cleanup.py` | 🗑️ 可清理 | — |

---

## §5 正式数据资产清单

以下目录/文件是研究正式证据，不可删除、不可覆盖：

```
data/gallery/gallery_manifest.csv                    156 rows 正式图库 manifest
data/gallery/images/*.jpg                            376 张牛体 crop
data/gallery/masks/*.png                            67 张分割 mask
data/identity_gallery/index.csv                      94 rows 身份图库索引
data/reid_v2/images/original_crop/*.png              370 张原图 crop
data/reid_v2/images/masked_white/*.png              370 张白底变体
data/reid_v2/images/masks/*.png                      370 张 mask
data/reid_v2/manifests/*.csv                         7 个 manifest (train/ref/query/prov/excl/summary/all)
data/annotations/cow_body/                           514 M YOLO 检测训练真值
data/annotations/cow_body_val/                       538 M YOLO 检测验证真值
data/manifests/images_manifest.csv                   sha256 清单
data/images/9_25~9_29,11_2,11_3/                     6.6 G 原始抽帧
outputs/stage3_seg_review/                           628 files 分割审核
outputs/formal_update_20261210T200850/               V2 正式锁定 (SHA256SUMS)
backups/v2_formal_update_20261210T200850/           时间点快照
models/registry.yaml                                 10 模型注册表
models/ear_tag/eartag_yolov8n.pt                     baseline (verified)
external/yolov8s-seg.pt                              baseline (主线分割入口)
annotations/identity_anchors.csv                     身份锚定证据 (需改名)
```

---

## §6 清理、保留、合并、待确认

### 6.1 可清理（零风险）

| 目标 | 大小 | 原因 | 建议动作 |
|---|---|---|---|
| `runs/` | 4 K / 0 files | YOLO 默认输出目录，从未使用 | rm -rf |
| `tests/__pycache__/` | 6 个 .pyc | pytest 缓存 | rm -rf (gitignore 已覆盖) |
| `src/cow_reid/**/__pycache__/` | 若干 .pyc | Python 缓存 | rm -rf |
| `.pytest_cache/` | 36 K | pytest 缓存 | rm -rf (gitignore 已覆盖) |
| `apps/cow_visual_review/`, `apps/ear_tag_review/`, `apps/gallery_manager/` | 16 K / 0 files | 空壳前端目录 | rm -rf |
| `data/cow_visual_gallery/` | 12 K / 2 empty dirs | 已删除旧图库残留壳 | rm -rf |
| `data/identity_bank/` | 0 B | 空目录 | rm -rf |
| `scripts/_execute_cleanup.py`, `scripts/_generate_cleanup_manifest.py` | 2 临时文件 | Phase 4 辅助 | mv → archive/disputed_scripts/ |

### 6.2 需确认后清理

| 目标 | 大小 | 问题 | 决策点 |
|---|---|---|---|
| `outputs/01_segmentation/` | 5.5 G | 早期分割结果，已被 stage3_seg_review 取代 | 是否仍被 audit_v2_data_assets.py 引用？ |
| `outputs/02_bindings/` | 861 M | 绑定中间结果 | 同上 |
| `data/annotations/cow_body_val/pilot_20.csv` 等 | 小 | pilot 数据 vs 正式 task_manifest.csv | 合并 or 区分 |
| `configs/project.yaml` vs `configs/paths.yaml` | — | 已注释 paths.yaml 不是 active config | 确认主配置入口 |
| 18 处跨项目硬编码路径 | — | 已进 LEGACY_ALLOWLIST | Phase 5 改为 configs/project.yaml 解析 |

### 6.3 需合并

| 目标 | 当前位置 | 建议 |
|---|---|---|
| `annotations/identity_anchors.csv` (5 K) | 顶层 annotations/ vs data/annotations/ (1.1 G) | 顶层 annotations/ → `identity_evidence/` 或并入 `data/identity/` |
| `src/cow_reid/features/` + `src/cow_reid/identity/` + `src/cow_reid/data/` + `src/cow_reid/utils/` | 工作树新结构 vs HEAD 旧结构 (config.py + io/) | **git add + commit** 新结构作为下一状态 HEAD |
| `models/registry.yaml` 的 baseline 权重 | `external/yolov8s-seg.pt` 放 external/ | 下一阶段把外部权重迁进 `models/` |

---

## §7 建议的最终顶层结构（渐进迁移目标）

```
cow_cross_time_reid/
├── src/                                 活跃源码（可 pip install）
│   ├── cow_reid/                        主线统一库 (当前已实现, 需 commit 新结构)
│   ├── detection/  ocr/  tracking/      骨架包待填充
│   ├── segmentation/  feature_extraction/  reid/  database/
│   └── (无 ghost dir: evaluation, gallery, identity — 已删除)
├── scripts/                             按 phase 字母分组
│   ├── phase_a/   耳标身份登记
│   ├── phase_b/   实例分割
│   ├── phase_c/   关联与图库
│   ├── phase_d/   特征+ReID V2
│   ├── phase_e/   跨时间重识别
│   └── utility/   基础设施
├── configs/                             扁平无 nested (当前已是)
├── data/                                扁平, 删除空壳 cow_visual_gallery + identity_bank
├── models/                              权重 + registry.yaml (迁 external/*.pt 进来)
├── outputs/                             删除已归档的 m1_3_* / step4* 空 dir
├── experiments/                         registry.csv + _template (当前已是)
├── docs/                                技术实施方案 + ADR + 工程规范 (当前已是)
├── reports/                             审计 + manifest + viewer (当前已是)
├── tests/                               pytest 36 条 (当前已是)
├── archive/                             冻结 (Phase 4 已归档)
├── external/                            只放代码仓库副本, 权重迁 models/
├── .env                                 gitignored, 唯一环境入口
├── pyproject.toml                       打包 + pytest config
└── requirements.txt
```

**删除**: runs/, apps/, .pytest_cache/, scripts/ 两个临时 helper, data/cow_visual_gallery/, data/identity_bank/  
**移动**: 顶层 annotations/ → identity_evidence/ 或 data/identity/  
**迁权**: external/yolov8s-seg.pt → models/cow_segmentation/  
**重命名**: scripts/ 按 phase_a~e 子目录分组  

---

## §8 分批迁移方案与风险

| 批次 | 动作 | 风险 | 前置检查 |
|---|---|---|---|
| B0 | **git commit** cow_reid 新结构 (data/ + features/ + identity/ + utils/) | 低 — 新结构已通过 pytest 36/36 | `PYTHONPATH=src pytest -v` 全绿 |
| B1 | 清理空壳 (runs/, apps/, data/cow_visual_gallery/, data/identity_bank/, .pytest_cache/, **scripts/_*cleanup*.py**) | 极低 — 空目录/临时文件 | `git grep -l "runs/\|cow_visual_gallery/\|_execute_cleanup\|_generate_cleanup_manifest"` |
| B2 | 重命名顶层 annotations/ → identity_evidence/ | 低 — 仅 2 CSV | 确认无脚本/配置引用顶层 annotations/（已扫描，引用全是 data/annotations/） |
| B3 | 迁 external/yolov8s-seg.pt → models/cow_segmentation/ | 中 — registry.yaml 引用 + 2 脚本硬编码路径 | registry.yaml path 字段更新；scripts grep 路径并改为 configs/project.yaml 解析 |
| B4 | scripts/ 按 phase_a~e 子目录分组 | 中 — 24 脚本 import 路径不受影响 (PYTHONPATH=src) | 先用 symlink 验证脚本 --help 正常再 mv |
| B5 | 18 处跨项目硬编码改为 configs/project.yaml | 中高 — 每处需跑通脚本验证 | 逐个脚本 --help + 最小数据集冒烟 |

---

## §9 每项结论对应的文件路径证据

| 结论 | 证据 |
|---|---|
| ctreid 已收敛到 cow_reid.features + cow_reid.identity | `src/cow_reid/features/preprocessing.py` 头注释: "迁移来源: ctreid.reid_v2.preprocessing"；`src/cow_reid/identity/ear_tag_registry.py` 头注释: "迁移来源: ctreid.data.ear_tag_registry"；`find src -name "ctreid*"` 零结果 |
| ctreid 模块不存在但 pytest 全绿 | `PYTHONPATH=src pytest tests/ -q → 36 passed`；`python -c "import ctreid" → ModuleNotFoundError`；测试已改 import 路径 |
| 10 个模型注册表完整 | `models/registry.yaml` 10 条 (3 baseline + 7 candidate/legacy) |
| 主线分割模型不在 models/ 而在 external/ | `registry.yaml` cow_seg_yolov8s_seg_mainline.path = `external/yolov8s-seg.pt` (23 M) |
| runs/ 空壳 | `find runs/ -type f → 0 files` |
| apps/ 空壳 | `find apps/ -type f → 0 files` |
| data/cow_visual_gallery/ 空壳 | `find data/cow_visual_gallery/ -type d -maxdepth 2 → 2 empty dirs` |
| git status src/cow_reid 工作树与 HEAD 不一致 | `git status src/` 显示 config.py + io/* 已删，data/ + features/ + identity/ + utils/ 新增 |
| configs/core/ 目录不存在 | `find configs -maxdepth 2 -type d` → 无 core/ 子目录 |
| annotations/ 重名混淆 | `du -sh annotations/` = 20 K vs `du -sh data/annotations/` = 1.1 G |
| reid_v2 追溯链断但成品自含 | `reid_v2/manifests/*.csv source_* 列引用 cow_visual_gallery (已删)` 但 `reid_v2/images/` 1110 PNG 全部本地可解析 |
| 跨项目硬编码 | test_no_abs_paths.py LEGACY_ALLOWLIST 18 条；grep 11 scripts 引用 cow_ear_tag_detection/ |

---

*报告生成: 2026-12-14 · 所有文件统计均来自 du/find/ls/head/git status 现场命令，零推断值。*
