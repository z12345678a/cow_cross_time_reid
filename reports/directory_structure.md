# 目录结构（当前状态快照）

> 项目：CowCrossTime-ReID（`/data1/cow_multiview_new/cow_cross_time_reid/`）
> 快照时间：2026-12-14
> 口径：只读盘点；不含 `.git/` 内部对象。目录规模为该目录下全部内容的递归统计。
> 配套文件：[file_inventory.csv](file_inventory.csv)（逐文件清单）、[project_file_audit.md](project_file_audit.md)（问题分析）、[proposed_directory_structure.md](proposed_directory_structure.md)、[migration_plan.md](migration_plan.md)

---

## 1. 总量指标

| 指标 | 数值 | 说明 |
|---|---:|---|
| 项目总大小 | 20 GB | `du -sh .` |
| 文件数（不含 `.git`） | 25,145 | 常规文件 |
| 目录数 | 1,827 | 其中空目录 91 |
| 符号链接 | 223 | 其中断链 11 |
| 硬链接文件 | 1,050 | 标注工作区硬链接，不额外占空间 |
| `.git` | 1.7 MB | 仅跟踪文本类资产 |
| 文件类型 | jpg 16,023 / png 7,826 / npz 409 / csv 299 / py 78 / md 85 / json 47 / mp4 26 / pt 10 / onnx 4 / pth 2 | |

**体积构成**：`data/` 8.3 GB（41%）、`outputs/` 7.0 GB（35%）、`archive/` 4.4 GB（22%）；`models/` 180 MB、`external/` 87 MB、其余合计 < 3 MB。

---

## 2. 顶层目录一览

| 目录/文件 | 文件数 | 大小 | 职责 | 状态 |
|---|---:|---:|---|---|
| `data/` | 8,844 | 8.3 GB | 身份、图库、特征、抽帧、标注、V2 数据集 | 混合：正式资产 + 可重建中间层 |
| `outputs/` | 10,391 | 7.0 GB | 运行产物（历史流水线 + 冻结实验 + 迁移候选） | 混合：冻结实验 + 历史 + 临时 |
| `archive/` | 5,393 | 4.4 GB | 旧流水线/旧版本/项目历史归档 | 归档（废弃候选，待确认） |
| `models/` | 8 | 180 MB | 耳标检测、牛体分割、旧 ReID 权重 + 登记表 | 正式资产 |
| `external/` | 364 | 87 MB | 第三方牛体分割仓库（含内嵌 `.git` 30 MB）与 COCO 分割权重 | 正式资产（第三方） |
| `scripts/` | 74 | 1.7 MB | 实际执行入口（65 个 `.py`） | 代码：5 个 V2 核心 + 50 个 legacy |
| `src/` | 0 | 32 KB | 原 `cow_reid`/`ctreid` 包位置 | **空骨架（代码已丢失）** |
| `apps/` | 0 | 16 KB | 前端页面骨架 | 空骨架 |
| `runs/` | 0 | 4 KB | 预留运行目录 | 空目录 |
| `tests/` | 6 | 44 KB | 单元/合规测试 | 代码（当前不可运行） |
| `configs/` | 7 | 44 KB | YAML 配置（1 个已废弃） | 代码：配置 |
| `experiments/` | 10 | 48 KB | 实验元数据模板与登记表 | 文档 |
| `docs/` | 5 | 84 KB | 技术方案、工程规范、ADR | 文档 |
| `reports/` | 19+ | 4.9 MB | 阶段报告、审计、身份图库浏览页 | 文档（正式） |
| `backups/` | 15 | 512 KB | V2 迁移前关键表备份 | 正式资产（备份） |
| `annotations/` | 2 | 20 KB | 根目录遗留旧身份表 CSV | 废弃候选 |
| `PROJECT_STRUCTURE.md` | 1 | 12 KB | 2026-12-09 旧结构说明（自标已过时） | 文档（过时） |
| `README.md` / `.env` / `.gitignore` / `requirements*.txt` | 5 | — | 项目入口与环境 | 正式 |

---

## 3. 注释目录树（深度 3）

```
cow_cross_time_reid/                                    25,145 files | 20 GB
├── data/                                                8,844 | 8.3 GB
│   ├── annotations/                                     1,066 | 1.1 GB   ← 奶牛身体标注（350+350 图，无标签）
│   │   ├── cow_body/                                      354 | 514 MB   v1/images + labels(空) + 试标清单
│   │   └── cow_body_val/                                  712 | 538 MB   抽样工作区 + 预览缩略图（硬链接）
│   ├── datasets/                                            0 | 4 KB    空骨架
│   ├── ear_tag_evidence/                                  281 | 276 MB   ← 9_25 耳标证据全帧
│   │   ├── 9_25/                                          128 | 142 MB   15 个 Ear ID 目录
│   │   └── 9_25_expanded/                                 153 | 134 MB   扩样证据
│   ├── features/                                          320 | 1.5 MB   ← 花纹特征库（npz）
│   │   ├── 9_25/                                           92 | 432 KB   89 npz + index
│   │   └── 9_25_expanded/                                 228 | 1.1 MB   226 npz + index（缺 identity_summary）
│   ├── gallery/                                           471 | 202 MB   ← V2 统一牛体图库
│   │   ├── gallery_manifest.csv                             1 | 208 KB   156 行
│   │   ├── images/                                        376 | 136 MB   94 样本 × 4 视图
│   │   └── masks/                                          94 | 66 MB    67 png + 27 未生成标记 csv
│   ├── identity/                                            4 | 32 KB    ← 身份三表（正式唯一入口）
│   ├── identity_gallery/                                   40 | 1.3 MB   ← Ear ID 图库软链接视图
│   │   └── by_observation/                                 38 | 1.2 MB   38 个 observation 目录
│   ├── identity_bank → archive/old_versions/identity_bank_v0   (符号链接)
│   ├── images/                                          4,898 | 7.1 GB   ← 早期抽帧（可重建中间层）
│   │   ├── 9_25/ 683 | 9_26/ 688 | 9_27/ 709 | 9_28/ 698 | 9_29/ 682
│   │   └── 11_2/ 719 | 11_3/ 719
│   ├── manifests/                                           5 | 2.6 MB   抽帧清单、审计、校验和
│   ├── raw/                                                0 | 8 KB
│   │   ├── videos/                                          0 | 4 KB    7 个 mp4 符号链接（指向耳标项目）
│   │   └── sampled_frames/                                  0 | 4 KB    空
│   ├── reid_v2/                                         1,510 | 93 MB    ← V2 ReID 数据集
│   │   ├── images/                                      1,110 | 58 MB   370 样本 × 3（crop/masked_white/mask）
│   │   ├── manifests/                                       7 | 812 KB  409 行清单（39 行文件缺失）
│   │   ├── recovery_9_26/                                  16 | 2.6 MB  9_26 恢复样本
│   │   ├── reports/                                       375 | 32 MB   比对页/异常复核页
│   │   └── configs/                                          1 | 8 KB
│   └── source_archive/                                    248 | 88 MB   ← 源数据软链接与隔离区
│       ├── ear_tag/                                          0 | 28 KB  7 个软链接 → 耳标项目
│       ├── legacy_reid_v2/                                   0 | 8 KB   软链接 → data/reid_v2/manifests
│       └── stage3_segmentation/                            248 | 88 MB  quarantine + stage3_root 软链接
├── outputs/                                            10,391 | 7.0 GB
│   ├── 00_audit/                                            30 | 5.4 MB  数据资产审计（V2 迁移输入）
│   ├── 01_segmentation/                                  8,135 | 5.5 GB  ← 牛体分割中间结果（9_25 / 9_25_expanded）
│   │   ├── 9_25/                                         2,339 | 1.7 GB masks 1,121 + overlays 1,121
│   │   └── 9_25_expanded/                                5,796 | 3.9 GB masks 2,785 + overlays 2,785
│   ├── 02_bindings/                                        664 | 861 MB  耳标-牛体绑定 C2/C3（4 套）
│   ├── 03_visual_database/                                  17 | 4.5 MB  Phase D 视觉库
│   ├── 09_reid_baseline/                                    16 | 95 MB   ← 冻结：第一版 ReID 模型与评估
│   ├── 10_cross_date_925_926/                              189 | 46 MB   ← 冻结：9_25→9_26 跨日期实验
│   ├── formal_update_20261210T200850/                      733 | 290 MB  ← 迁移候选树（临时）
│   ├── stage3_seg_review/                                  628 | 225 MB  分割人工审核源（instances/decisions）
│   ├── toy_baseline/                                         9 | 324 KB  玩具基线测试结果（非正式）
│   ├── m1_3_*（6 个）                                    ~2,750 | ~2.2 GB 历史阶段实验
│   └── step4*（14 个）                                   ~2,000 | ~2.2 GB 历史阶段实验
├── archive/                                             5,393 | 4.4 GB
│   ├── legacy_pipeline/                                 1,857 | 1.6 GB  00_audit / early_segmentation / step4_legacy
│   ├── old_versions/                                    3,241 | 2.5 GB  identity_bank_v0 / m1_3_run_2026-12-08 / models_detector / phase_c_legacy
│   └── project_history/                                   295 | 304 MB  old_outputs / old_reports / temporary_files
├── models/                                                  8 | 180 MB
│   ├── cow_segmentation/                                    4 | 130 MB  cow_yolov8s.{pt,onnx} + yolov8s_best.{pt,onnx}
│   ├── ear_tag/                                             1 | 6.2 MB  eartag_yolov8n.pt
│   ├── reid/                                                1 | 45 MB   reid_multiview_legacy.pth（legacy）
│   └── registry.yaml / README.md                            2 | 6 KB    权重登记表（SHA256/指标）
├── external/                                              364 | 87 MB
│   ├── yolov8s-seg.pt                                       1 | 23 MB   COCO 分割权重（当前脚本调用）
│   └── yolov8-cow-segmentation/                           363 | 64 MB   第三方仓库（含 .git 30 MB、runs 17 MB）
├── scripts/                                                74 | 1.7 MB  65 个 .py + README + legacy/README + __pycache__
├── src/{detection,evaluation,gallery,identity,reid,segmentation,tracking}/  0 | 32 KB  全空
├── apps/{ear_tag_review,cow_visual_review,gallery_manager}/                  0 | 16 KB  全空
├── reports/                                                19 | 4.9 MB  13 篇 md + 3 csv + identity_gallery_viewer/
├── docs/                                                    5 | 84 KB   adr / archive / 技术实施方案 / 工程规范
├── configs/                                                 7 | 44 KB   core / datasets / models / ear_tag_source.yaml / project.yaml(废弃)
├── tests/                                                   6 | 44 KB
├── experiments/                                            10 | 48 KB   _template + registry.csv
├── backups/v2_formal_update_20261210T200850/               15 | 508 KB  关键表 + SHA256SUMS
├── annotations/                                             2 | 20 KB  旧身份表（identity_anchors.csv / identity_registry.csv）
└── runs/                                                    0 | 4 KB   空
```

---

## 4. 空目录清单（91 个，均为骨架或已清空）

| 路径 | 说明 |
|---|---|
| `src/detection`、`src/evaluation`、`src/gallery`、`src/identity`、`src/reid`、`src/segmentation`、`src/tracking` | V2 代码骨架，未迁入代码 |
| `apps/ear_tag_review`、`apps/cow_visual_review`、`apps/gallery_manager` | V2 页面骨架 |
| `runs/` | 预留运行目录 |
| `data/datasets/`、`data/raw/sampled_frames/` | V2 数据骨架 |
| `docs/architecture/`、`docs/data/`、`docs/experiments/` | 文档骨架 |
| `archive/project_history/old_configs`、`old_gallery_versions`、`old_scripts` | 预留归档位（未使用） |
| `data/annotations/cow_body/v1/labels` | 350 张图尚无 YOLO 标签 |
| `outputs/step4b4_coco_mask_yoloseg_export/{labels,logs,validation}` 等 | 历史阶段空产物目录 |

---

## 5. 关键符号链接

| 链接 | 指向 | 状态 |
|---|---|---|
| `data/identity_bank` | `archive/old_versions/identity_bank_v0` | 有效（旧图库 v0 的第二入口） |
| `data/raw/videos/9_25.mp4` … `11_3.mp4`（7 个） | `/data1/.../cow_ear_tag_detection/raw_videos/` | 有效（跨项目只读） |
| `data/source_archive/ear_tag/{9_25_evidence,9_26_evidence,9_25_pool,9_26_pool,decisions,identity_registry.csv}` | `/data1/.../cow_ear_tag_detection/` | 有效（跨项目只读） |
| `data/source_archive/stage3_segmentation/stage3_root` | `outputs/stage3_seg_review` | 有效 |
| `data/source_archive/legacy_reid_v2/manifests` | `data/reid_v2/manifests` | 有效 |
| `data/identity_gallery/by_observation/*/images/*.jpg`（94） | `data/gallery/images/.../cow_crop.jpg` | 全部有效 |
| `data/identity_gallery/by_observation/*/masks/*.png`（67） | `data/gallery/masks/.../binary_mask.png` | 全部有效 |
| `outputs/formal_update_.../candidate/migrate/data/source_archive/legacy_reid_v2/gallery` | `data/cow_visual_gallery`（已删除） | **断链** |
| `archive/legacy_pipeline/step4_legacy/step4b4_.../images/*.jpg`（10 个） | `data/annotations/cow_body/v1/images/`（文件已不存在） | **断链** |

---

## 6. 与旧文档的差异（需注意）

| 旧文档说法 | 当前实际 |
|---|---|
| `README.md`：`src/cow_reid/` 为核心算法库 | `src/` 下 0 个文件；`cow_reid` 包已从工作区删除（git HEAD 中仍有 7 个文件） |
| `PROJECT_STRUCTURE.md`：`data/cow_visual_gallery/` 为正式图库 | 该目录已不存在；正式图库为 `data/gallery/` |
| `data/reid_v2/README.md`：依赖 `src/ctreid/reid_v2/preprocessing.py` | `src/ctreid` 从未进入 git，当前不存在 |
| `PROJECT_STRUCTURE.md`：`data/identity/registry/`、`data/ear_tag_evidence/9_25/full_frames/` | 实际为 `data/identity/*.csv` 与 `data/ear_tag_evidence/9_25/<ear_id>/` |
| 报告称 9_25 身份库 15 个 | 图库 15 个 ID；`identity_observations` 中 9_25 有 19 个 observation（0830/0854/0864/0877 无可用图） |
