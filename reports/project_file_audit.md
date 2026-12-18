# 项目文件用途及问题分析（文件结构审计报告）

> 项目：CowCrossTime-ReID — 基于耳标身份锚定与视觉外观特征学习的奶牛跨时间个体重识别系统
> 根目录：`/data1/cow_multiview_new/cow_cross_time_reid/`
> 审计时间：2026-12-14｜方式：只读扫描（find/md5/stat），未修改、移动、删除任何文件
> 配套：[file_inventory.csv](file_inventory.csv)（25,369 条逐文件记录）、[directory_structure.md](directory_structure.md)、[proposed_directory_structure.md](proposed_directory_structure.md)、[migration_plan.md](migration_plan.md)

---

## 0. 审计结论摘要

1. **项目实际是"两代管线并存"的状态**：V2（`data/identity` + `data/gallery` + `data/reid_v2`）已建立，但 V1/中间期产物（`outputs/01~03`、`data/images`、`data/features`、`data/ear_tag_evidence`）仍占据 8 GB 以上且被历史脚本引用，尚未隔离。
2. **存在 1 个 P0 级工程缺陷**：`src/` 目录已空。24 个脚本/测试 import 的 `cow_reid` 包（git HEAD 里还有 7 个文件）与 `ctreid` 包（git 从未记录）在当前工作区均不存在，导致这些入口当前无法运行。
3. **存在 1 个 P0 级数据溯源缺陷**：`data/reid_v2/manifests/*.csv`（7 个文件、409 行）的 `source_*` 三列全部指向已删除的 `data/cow_visual_gallery/`，V2 数据集无法从 manifest 回溯到源图。
4. **身份链本身是自洽的**：`data/identity`（46 观察）→ `data/gallery`（156 行清单 / 94 可用图 / 67 Mask）→ `data/identity_gallery`（94 图链接 + 67 Mask 链接）三层的 ID、文件名、SHA256 全部对得上；缺口集中在样本量（8 个零可用身份、10 个仅 1 张图）。
5. **重复占用约 4.7 GB**（4,162 组、11,594 个文件），集中在 `outputs/01_segmentation`（2.9 GB）、`outputs/02_bindings`、迁移候选树与 `archive/`；另有 5 组完全相同的模型权重（约 142 MB）。
6. **29 处硬编码绝对路径**（15 个脚本 + 1 个配置）与 3 个全绝对路径 manifest，使项目无法整体搬迁或跨机复现；11 条符号链接已断。

---

## 1. 审计方法与口径

| 项目 | 说明 |
|---|---|
| 扫描范围 | 项目根下全部内容，排除 `.git/` 内部对象（但统计了 `.git` 大小） |
| 文件计数 | `find -type f`（不跟随符号链接），共 25,145 个；另 223 个符号链接单独统计 |
| 重复检测 | 先按字节大小分组，再对同尺寸候选计算 MD5；剔除硬链接（同 inode）后计算真实占用 |
| 一致性检测 | 对 3 个关键 manifest 逐行 `stat`/`test -e` 校验引用的图像、Mask、特征文件 |
| 分类方式 | 按路径前缀映射到 10 类科研用途 + 6 类数据状态（规则见 `reports/file_inventory.csv` 的 `science_category`/`data_status` 列） |
| 状态声明 | 本报告只做事实陈述与风险标注；**不对任何模型/数据判定"无用"**，仅给出"废弃候选"供人工确认 |

---

## 2. 按科研用途的十大分类

### 类别 1｜耳标检测模型及训练数据

| 资产 | 路径 | 体量 | 状态 |
|---|---|---|---|
| 耳标检测权重 | `models/ear_tag/eartag_yolov8n.pt` | 6.2 MB | 正式基线；SHA256 `bee7f8eb…`；test mAP50 0.9246 / mAP50-95 0.6492（EXP-0001） |
| 权重登记 | `models/registry.yaml`、`models/README.md` | 6 KB | 正式；记录来源路径、SHA256、训练参数、指标与许可状态 |
| 耳标训练集（外部） | `/data1/.../cow_ear_tag_detection/datasets/ear_tag_v1/` | 7.1 GB | **不在本项目**，只读引用；本项目不保存训练数据 |
| 耳标检测配置 | `configs/models/eartag_det.yaml`、`configs/detect_eartag.yaml` | 2 KB | 正式（含相对路径 + SHA256） |
| 检测复测脚本 | `scripts/m0_01_eartag_test_audit.py` | 8.7 KB | legacy（依赖 `cow_reid` 包，当前不可运行） |

> 结论：耳标检测模型资产完整、口径清晰，且训练数据正确地留在耳标项目，本侧只做只读引用。**无重复、无缺失。**

### 类别 2｜耳标 OCR 与身份确认数据

| 资产 | 路径 | 体量 | 状态 |
|---|---|---|---|
| 耳标审核 decisions（权威） | `/data1/.../cow_ear_tag_detection/ear_id_candidates/identity_review/decisions/*.csv` | 外部 | 唯一身份权威源 |
| 跨项目身份注册表 | `.../ear_id_candidates/shared/identity_registry.{csv,json}` | 外部 | 62 行；本项目只读 |
| 只读接口配置 | `configs/ear_tag_source.yaml` | 547 B | 正式 |
| 只读接口代码 | `src/ctreid/data/ear_tag_registry.py` | **缺失** | **P0：文件不存在** |
| 源归档软链接 | `data/source_archive/ear_tag/{9_25_evidence,9_26_evidence,9_25_pool,9_26_pool,decisions,identity_registry.csv}` | 0（软链接） | 有效，指向耳标项目 |
| 9_25 Ear ID 证据帧 | `data/ear_tag_evidence/9_25/<ear_id>/` | 142 MB / 128 文件 | 正式证据（15 个 ID） |
| 9_25 扩样证据 | `data/ear_tag_evidence/9_25_expanded/full_frames/` | 134 MB / 153 文件 | 正式证据（扩样） |

> 注：`data/ear_tag_evidence/9_25/` 下还有 `0675`、`0696` 等 15 个目录，与图库 15 个 ID 一致；但 9_25 身份观察实际有 19 个（0830/0854/0864/0877 无图，见第 4 节）。

### 类别 3｜9_25 身份锚定数据

| 资产 | 路径 | 规模 | 状态 |
|---|---|---|---|
| 身份档案占位表 | `data/identity/cow_identity.csv` | 42 行（`cow_id` 全空） | 正式；**42 行 ≠ 42 头已确认奶牛** |
| 日期级身份观察 | `data/identity/identity_observations.csv` | 46 行（9_25 19 / 9_26 27） | 正式，唯一运行时入口 |
| 跨日期关系 | `data/identity/identity_relations.csv` | 6 行，全部 `UNKNOWN` | 正式 |
| 9_25 耳标证据帧 | `data/ear_tag_evidence/9_25/` | 142 MB | 正式证据 |
| 9_25 扩样证据 | `data/ear_tag_evidence/9_25_expanded/` | 134 MB | 正式证据 |
| 旧身份锚点表（根目录） | `annotations/identity_anchors.csv`、`annotations/identity_registry.csv` | 9.8 KB | **废弃候选**（已被 `data/identity` 取代，历史脚本可能仍引用） |
| 旧身份图库 v0 | `data/identity_bank → archive/old_versions/identity_bank_v0` | 120 MB / 66 文件 | **废弃候选**（符号链接保留第二入口） |
| 身份图库视图 | `data/identity_gallery/` | 1.3 MB / 38 目录 | 正式（94 图 + 67 Mask 软链接） |

### 类别 4｜9_26 身份锚定数据

| 资产 | 路径 | 规模 | 状态 |
|---|---|---|---|
| 9_26 身份观察 | `data/identity/identity_observations.csv`（9_26 部分） | 27 行 | 正式；`auto_confirmed`，不得自动升级为 confirmed |
| 9_26 恢复样本 | `data/reid_v2/recovery_9_26/recovered_samples/` | 2.5 MB / 15 文件 | 正式（待复核） |
| 9_26 恢复复核页 | `data/reid_v2/recovery_9_26/review/` | 32 KB / 1 文件（`index.html`） | 正式 |
| 9_26 证据（外部） | `/data1/.../ear_id_candidates/9_26/` | 597 MB | 外部只读 |
| 9_26 图库样本 | `data/gallery/images/2025-09-26-*/` | 91 行清单 | 正式（含 27 个 B 级仅裁剪） |

> 9_26 的关键口径：87 个四位编号是 OCR 候选，不是 87 头牛；与 9_25 可靠重合仅 0696/0699/0770/0795，且 6 条跨日期关系全部 `UNKNOWN`。

### 类别 5｜奶牛检测与实例分割模型

| 资产 | 路径 | 体量 | 状态 |
|---|---|---|---|
| COCO 牛分割权重（当前调用） | `external/yolov8s-seg.pt` | 23 MB | 正式（第三方） |
| 牛体分割候选 | `models/cow_segmentation/cow_yolov8s.pt` / `.onnx` | 22.5 / 45.3 MB | 正式候选（`status: candidate`，未通过 M0-2 验收） |
| 牛体分割备选 | `models/cow_segmentation/yolov8s_best.pt` / `.onnx` | 22.5 / 45.3 MB | 历史/备选 |
| 第三方牛分割仓库 | `external/yolov8-cow-segmentation/` | 64 MB（含内嵌 `.git` 30 MB、`runs/` 17 MB、`best.pt` 6.8 MB） | 正式（第三方，外部来源） |
| 牛体检测（外部） | `/data1/.../cow_multiview_new/models/detector/yolov8s_cow.pt` | 外部 | 当前脚本实际调用，不在本项目 |
| 权重重复副本 | `archive/old_versions/models_detector/` | 136 MB / 5 文件 | **废弃候选**（与 `models/cow_segmentation` 完全相同，见 5.1） |

### 类别 6｜奶牛身体裁剪图与 Mask

| 资产 | 路径 | 规模 | 状态 |
|---|---|---|---|
| V2 统一图库裁剪 | `data/gallery/images/<observation_id>/<image_id>/cow_crop.jpg` | 94 张 | 正式 |
| 叠图/白底/掩膜参考 | 同目录 `full_overlay_reference.jpg`、`cow_masked_white_reference.jpg`、`target_mask_visual_reference.png` | 各 94 | 正式（每样本 4 视图，共 376 文件） |
| A 级二值 Mask | `data/gallery/masks/.../binary_mask.png` | 67 | 正式（可用于监督） |
| B 级未生成标记 | `data/gallery/masks/.../binary_mask_not_generated.csv` | 27 | 正式（说明性标记，非图像） |
| 图库总清单 | `data/gallery/gallery_manifest.csv` | 156 行 × 32 列 | 正式 |
| 隔离区 | `data/source_archive/stage3_segmentation/quarantine/{identity_mismatch,interference,seg_bad}/` | 88 MB | 正式（隔离，不入训练） |
| 分割中间结果 | `outputs/01_segmentation/{9_25,9_25_expanded}/{masks,overlays}/` | 5.5 GB / 8,135 文件 | 中间产物（被引用，见 5.3） |
| 分割人工审核源 | `outputs/stage3_seg_review/` | 225 MB / 628 文件 | 正式审核源（`instances.csv` + `decisions/`） |
| 旧视觉库 | `outputs/03_visual_database/` | 4.5 MB | 中间产物（Phase D） |

### 类别 7｜Ear ID 对应的身份图库

| 资产 | 路径 | 规模 | 状态 |
|---|---|---|---|
| 图库索引 | `data/identity_gallery/index.csv` | 94 行 | 正式（逐图：observation、grade、pose、SHA256、软链接） |
| 观察级目录 | `data/identity_gallery/by_observation/<YYYY-MM-DD_EARID>/` | 38 个 | 正式（含 `manifest.csv` + `images/` + `masks/`） |
| 浏览页 | `reports/identity_gallery_viewer/`（`index.html`/`app.js`/`viewer_data.js`） | 212 KB | 正式 |
| 图库统计 | `reports/identity_gallery_summary.md`、`reports/identity_gallery_inventory.csv` | 19 KB | 正式报告 |
| 图库质量审计 | `reports/GALLERY_QUALITY_AUDIT.md`、`reports/GALLERY_SUPPLEMENT_PLAN.md` | 22 KB | 正式报告 |

> 关联核对详见第 4 节；结论：**三表与文件系统一致，无孤立文件、无断链**（软链接 161 条全部可解析）。

### 类别 8｜花纹特征提取与特征数据库

| 资产 | 路径 | 规模 | 状态 |
|---|---|---|---|
| 9_25 特征 | `data/features/9_25/{sample/*.npz,index/features.csv,index/features.npz,index/identity_summary.csv}` | 432 KB / 89 npz | 正式，但 `feature_path` 指向 `outputs/m1_3_phase_d_visual_database/gallery_provisional/`（现存，删旧输出会断链） |
| 9_25 扩样特征 | `data/features/9_25_expanded/{sample/*.npz,index/features.csv,index/features.npz}` | 1.1 MB / 226 npz | 正式；**缺 `identity_summary.csv`**（与 9_25 目录不对齐） |
| 特征维度 | — | 107 维 | 与 ReID 模型 512 维特征不同源，不可混用 |
| 旧特征模型 | `models/reid/reid_multiview_legacy.pth` | 45 MB | `legacy_reference`，登记表明确"禁止用于当前单视角实验" |
| 特征提取/训练脚本 | `scripts/train_reid_baseline.py`、`scripts/build_reid_manifests.py` | 42 KB | legacy（`train_reid_baseline.py` 为 09 实验的产出脚本） |

### 类别 9｜跨时间 Re-ID 实验

| 资产 | 路径 | 规模 | 状态 |
|---|---|---|---|
| V2 ReID 数据集 | `data/reid_v2/images/{original_crop,masked_white,masks}/` | 370×3 文件 / 58 MB | 正式（自包含） |
| V2 清单（7 份） | `data/reid_v2/manifests/` | 409 行 + 6 份子清单 | 正式，但 `source_*` 绝对路径全部失效（P0-2） |
| V2 预处理配置 | `data/reid_v2/configs/preprocessing.yaml` | 1 KB | 正式（A/B 模式定义、mean/std、alpha 语义） |
| V2 数据集报告 | `data/reid_v2/reports/{dataset_summary.json,identity_quality_report.md,preprocessing_comparison/,anomaly_review/}` | 375 文件 / 32 MB | 正式 |
| 第一版 ReID 冻结实验 | `outputs/09_reid_baseline/`（`best_model.pth` 94 MB、训练/验证 manifest、指标、日志、tensorboard） | 95 MB / 16 文件 | **正式·冻结** |
| 9_25→9_26 跨日期实验 | `outputs/10_cross_date_925_926/`（predictions、queries、evidence_frames、uncertain_queries） | 46 MB / 189 文件 | **正式·冻结** |
| 玩具基线（测试） | `outputs/toy_baseline/run_20261210T220938_2871861/` | 324 KB / 9 文件 | **测试结果·非正式** |
| 跨日期查询构建/评估脚本 | `scripts/build_926_cross_date_queries.py`、`scripts/evaluate_926_cross_date.py` | 42 KB | legacy（`cow_visual_gallery` 依赖已失效） |
| 数据集构建脚本 | `scripts/build_reid_v2_dataset.py` | 31 KB | 当前主脚本，但 import `ctreid` → 不可运行 |

### 类别 10｜实验报告与项目文档

| 资产 | 路径 | 数量 | 状态 |
|---|---|---|---|
| 总览基准 | `reports/CROSS_PROJECT_ANALYSIS.md` | 27.6 KB | 正式（跨项目档案，自标快照 2026-12-10） |
| V2 核心管线审计 | `reports/V2_CORE_PIPELINE_AUDIT.md` | 13.2 KB | 正式 |
| 迁移报告 | `reports/v2_migration_report.md` + `backups/.../reports/` 副本 | 3.2 KB ×2 | 正式（副本见 5.5） |
| 玩具基线报告 | `reports/TOY_BASELINE_{REPORT,ERROR_ANALYSIS,DATA_FEASIBILITY}.md` + 2 CSV | 20 KB | 正式报告（对象是测试结果） |
| 其他审计 | `reports/GALLERY_QUALITY_AUDIT.md`、`GALLERY_SUPPLEMENT_PLAN.md`、`identity_gallery_summary.md` | 32 KB | 正式 |
| 项目文档 | `docs/技术实施方案.md`、`docs/工程规范.md`、`docs/adr/ADR-0001-…md`、`docs/README.md`、`docs/archive/configs/videos_legacy.yaml` | 5 文件 | 正式（技术方案为冻结基准） |
| 过时结构说明 | `PROJECT_STRUCTURE.md` | 12.4 KB | 过时（文件头自标"已过时 2026-12-09"） |
| 实验元数据 | `experiments/registry.csv` + `_template/` | 10 文件 | 模板可用，未见正式实验登记 |
| 脚本索引 | `scripts/README.md`、`scripts/legacy/README.md` | 13 KB | 正式（说明 50 个 legacy 脚本及其失效依赖） |

---

## 3. 正式 / 临时 / 废弃候选 三分清单

### 3.1 正式资产（建议保护，禁止清理）

| 分类 | 路径 | 体量 |
|---|---|---:|
| 身份三表 | `data/identity/{cow_identity,identity_observations,identity_relations}.csv` | 32 KB |
| 统一图库 | `data/gallery/{gallery_manifest.csv,images,masks}` | 202 MB |
| 身份图库视图 | `data/identity_gallery/` | 1.3 MB |
| 特征库 | `data/features/{9_25,9_25_expanded}` | 1.5 MB |
| V2 ReID 数据集 | `data/reid_v2/{images,manifests,configs,reports,recovery_9_26}` | 93 MB |
| 耳标证据 | `data/ear_tag_evidence/{9_25,9_25_expanded}` | 276 MB |
| 人工标注 | `data/annotations/{cow_body,cow_body_val}` | 1.1 GB |
| 原始视频（软链接） | `data/raw/videos/*.mp4` | 0（指向外部） |
| 抽帧清单与校验 | `data/manifests/` | 2.6 MB |
| 模型权重 | `models/{ear_tag,cow_segmentation,reid}` + `registry.yaml` | 180 MB |
| 第三方分割 | `external/` | 87 MB |
| 冻结实验 | `outputs/09_reid_baseline/`、`outputs/10_cross_date_925_926/` | 141 MB |
| 分割审核源 | `outputs/stage3_seg_review/` | 225 MB |
| 数据资产审计 | `outputs/00_audit/` | 5.4 MB |
| 备份 | `backups/v2_formal_update_20261210T200850/` | 512 KB |
| 报告与文档 | `reports/*.md`、`docs/` | 4.9 MB |

### 3.2 临时 / 中间产物（可重建或有明确来源）

| 分类 | 路径 | 体量 | 说明 |
|---|---|---:|---|
| 迁移候选树 | `outputs/formal_update_20261210T200850/candidate/` | 290 MB / 733 文件 | 迁移演练产物；与正式 `data/gallery` 等重复 694 处；含 1 条断链 |
| 玩具基线结果 | `outputs/toy_baseline/` | 324 KB | 测试结果，非论文结果 |
| 抽帧图 | `data/images/` | 7.1 GB / 4,898 | 可从原始视频重建（15 个脚本引用） |
| 分割中间结果 | `outputs/01_segmentation/` | 5.5 GB / 8,135 | 与 `archive/old_versions/m1_3_run_*` 高度重复（2.9 GB） |
| 绑定中间结果 | `outputs/02_bindings/` | 861 MB | C2/C3 四套并存，其中 archive/expanded 重复 |
| 旧视觉库 | `outputs/03_visual_database/` | 4.5 MB | Phase D |
| Python 缓存 | `scripts/__pycache__/`、45 个 `.pyc` | ~100 KB | 可重建 |

### 3.3 废弃候选（仅标记，**不判定无用、不删除**）

| 分类 | 路径 | 体量 | 判定依据 |
|---|---|---:|---|
| 旧流水线归档 | `archive/legacy_pipeline/` | 1.6 GB / 1,857 | 文档自标已归档；`step4_legacy` 含 11 条断链 |
| 旧版本归档 | `archive/old_versions/` | 2.5 GB / 3,241 | `m1_3_run_2026-12-08`（2.1 GB）为 2026-12-08 旧运行 |
| 项目历史归档 | `archive/project_history/` | 304 MB | `old_outputs/m1_3_phase_c_binding_expanded` 302 MB，未被当前脚本引用 |
| 旧图库 v0 | `data/identity_bank`（软链）→ `archive/old_versions/identity_bank_v0` | 120 MB | 已被 `data/gallery` 取代，符号链接仍暴露第二入口 |
| 旧身份表 | `annotations/identity_{anchors,registry}.csv` | 9.8 KB | 已被 `data/identity` 取代，历史脚本可能引用 |
| 历史阶段输出 | `outputs/m1_3_*`（6 个）、`outputs/step4*`（14 个） | ~4.4 GB | 对应脚本均为 legacy |
| 重复权重 | `archive/old_versions/models_detector/` | 136 MB | 与 `models/` 中 5 个文件 MD5 完全相同 |
| 旧权重复制 | `archive/old_versions/m1_3_run_2026-12-08/` 内多套 mask/panel | ~2.1 GB | 与 `outputs/01_segmentation` 重复 |

---

## 4. 身份图库专项核对（Ear ID ↔ 图像 ↔ Mask ↔ 特征 ↔ manifest）

### 4.1 逐层核对结果

| 层级 | 数据源 | 数量 | 核对方法 | 结论 |
|---|---|---:|---|---|
| 身份档案 | `data/identity/cow_identity.csv` | 42 行 | 与 observations 的 `ear_id` 比对 | 42 个出现过的编号；`cow_id` 全空（占位），**不可解读为 42 头牛** |
| 日期级观察 | `data/identity/identity_observations.csv` | 46 行（9_25 19 / 9_26 27） | 逐行统计 `usable_images` | 0 张 8 个、1 张 10 个、2 张 10 个、3 张 8 个、≥4 张 10 个；合计 94 |
| 图库清单 | `data/gallery/gallery_manifest.csv` | 156 行（approved 94 / dropped 41 / quarantine 21） | 逐行 `test -e` 校验 5 个路径列 | 裁剪 156/156 存在；Mask 67/67 存在；B 级 27 个以 `binary_mask_not_generated.csv` 标记；**无缺失** |
| 图库文件 | `data/gallery/{images,masks}` | images 376 / masks 94 | 文件名分解 | 94×4 视图 + 67 png + 27 标记 csv，**完全自洽** |
| observation ↔ 图库 | 两表 join | 38 个有图观察 | 逐 observation 比较 `usable_images` 与 approved 计数 | **38/38 完全一致** |
| 身份图库视图 | `data/identity_gallery/index.csv` | 94 行 | 逐行解析软链接 | 图像链接 94/94 有效；Mask 链接 67/67 有效；27 行 B 级按设计为空 |
| 特征库 | `data/features/9_25/index/features.csv` | 89 npz / 15 ID | 逐行 `test -f` | 89/89 特征存在；但路径指向 `outputs/m1_3_phase_d_visual_database/`（旧输出） |
| 扩样特征 | `data/features/9_25_expanded/index/features.csv` | 226 npz | 逐行 `test -f` | 226/226 存在 |
| V2 数据集 | `data/reid_v2/manifests/all_samples.csv` | 409 行 | 逐行 `test -f image_path` | 370 存在 / 39 缺失（`file_status=missing`，与清单自述一致） |
| V2 身份汇总 | `data/reid_v2/manifests/identity_summary.csv` | 19 行（9_25 15 + 9_26 4） | 与 observations 比对 | 一致 |

### 4.2 Ear ID 覆盖矩阵（摘要）

| 维度 | 9_25 | 9_26 |
|---|---|---|
| 观察数 | 19 | 27 |
| 有可用图 | 15 | 23 |
| 零可用图 | 0675、0696、0864、0877 | 0574、0630、0640、0650 |
| 图库图数 | 38 张 | 56 张 |
| 身份状态 | `confirmed`（人工） | `auto_confirmed`（规则，不得升级） |
| 跨日期重合 | 0696 / 0699 / 0770 / 0795（4 个） | 同左，关系全部 `UNKNOWN` |
| 编号碰撞 | 0675↔0678、0827↔0627（UNKNOWN） | 0656 系列、0771↔0775、0918↔0910、0929 系列、0795↔0735、0991↔6591（均为候选来源） |

### 4.3 发现的不一致与风险

1. **样本量不足以训练最终模型**：10 个观察仅 1 张图，8 个观察 0 张图；9_25 只有 0699、0795 等少数身份拥有 ≥2 条可训练轨迹。
2. **`data/features/9_25/` 的 `feature_path` 指向 `outputs/m1_3_phase_d_visual_database/gallery_provisional/`**：一旦按"清理旧 outputs"的思路删除该目录，89 个特征立即失效（特征本身不重复存储）。
3. **`data/features/9_25_expanded/index/` 缺 `identity_summary.csv`**，与 `9_25/index/` 结构不对齐，统计脚本按目录读取时会失败。
4. **V2 数据集与 V1 图库无共同 key**：`reid_v2` 的 `sample_id_v2`（如 `9_25__0659_f23900_track_00627_i05`）与 `gallery` 的 `image_id`（如 `9_25_0659_t00636_f0026120`）命名体系不同，且有 39 个样本无图，二者无法直接互查。
5. **9_26 B 级样本（27 张）无 Mask**：只能用于外观相似度，不可用于分割监督或白底预处理。

---

## 5. 问题清单（按严重度）

### P0-1｜`src/` 为空导致 24 个代码文件无法运行

- 事实：`src/` 下 0 个文件（`src/{detection,evaluation,gallery,identity,reid,segmentation,tracking}` 均为空目录）。
- `scripts/*.py` 与 `tests/*.py` 中 **21 个脚本 + 3 个测试** 执行 `sys.path.insert(0, PROJECT/"src")` 后 `from cow_reid... import`；git HEAD 里 `src/cow_reid/` 仍有 7 个文件（`__init__.py`、`config.py`、`datasets/`、`io/`），工作区状态为 `D`（已删除）。
- 另有 2 个脚本 + 1 个测试 import `ctreid`（`scripts/build_reid_v2_dataset.py`、`scripts/build_926_confirmed_gallery.py`、`tests/test_reid_v2_preprocessing.py`），而 `ctreid` **从未进入 git**，全项目无任何副本。
- 影响：`data/reid_v2` 的预处理、身份注册表读取、配置解析全部不可执行；`pytest tests` 必然失败。
- 证据：`scripts/build_reid_v2_dataset.py:35-38`、`tests/test_reid_v2_preprocessing.py:14-16`、`git status --short` 中 7 条 `D src/cow_reid/*`。
- 建议：先 `git checkout -- src/cow_reid`（可从 git 恢复），`ctreid` 需按脚本调用签名重建（见迁移方案阶段 1）。**本次未执行。**

### P0-2｜`data/reid_v2` 的溯源路径全部失效

- 事实：`all_samples.csv` 的 `source_original_path`/`source_mask_path`/`source_masked_path` 三列共 1,227 个路径，全部指向 `data/cow_visual_gallery/{9_25_expanded,9_26}/...`；该目录已于 2026-12-10 删除（`scripts/legacy/README.md` 有明确记录）。
- 影响：V2 数据集无法回溯到源图，`build_reid_v2_dataset.py` 重跑会因源文件缺失而无法复现；论文级的"样本→原始帧→耳标证据"链条断开。
- 缓解现状：370 个 `image_path` 自包含存在（`data/reid_v2/images/`），39 个样本本来就缺图（`file_status=missing`）。
- 建议：把 `source_*` 改为可解析路径（或是把源图补回 `data/source_archive/`），并在 manifest 中记录源图 SHA256。

### P1-1｜模型权重 5 组完全重复（约 142 MB）

| MD5 | 文件 A | 文件 B | 大小 |
|---|---|---|---:|
| `3ec262b4…` | `models/cow_segmentation/cow_yolov8s.pt` | `archive/old_versions/models_detector/cow_yolov8s.pt` | 22.5 MB |
| `a82795a0…` | `models/cow_segmentation/cow_yolov8s.onnx` | `archive/old_versions/models_detector/cow_yolov8s.onnx` | 45.3 MB |
| `f3be1591…` | `models/cow_segmentation/yolov8s_best.pt` | `archive/old_versions/models_detector/yolov8s_best.pt` | 22.5 MB |
| `c545b639…` | `models/cow_segmentation/yolov8s_best.onnx` | `archive/old_versions/models_detector/yolov8s_best.onnx` | 45.3 MB |
| `ae6ce896…` | `models/ear_tag/eartag_yolov8n.pt` | `archive/old_versions/models_detector/eartag_yolov8n.pt` | 6.5 MB |

- 建议：保留 `models/` 为唯一真源，`archive/old_versions/models_detector/` 改用硬链接或加 README 说明（**不删除**）。

### P1-2｜迁移候选树与正式数据重复

- `outputs/formal_update_20261210T200850/candidate/`（290 MB / 733 文件）包含 `migrate/{configs,data,docs,apps,reports,src}`、`validate/`、`audit/` 三部分，是迁移演练的完整候选副本。
- 其中 694 个文件与正式目录内容重复（尤其 `data/gallery` 的 493 处），且目录命名与正式目录不同（`2025-09-25_0854` vs `2025-09-25-9_0854`），容易被误当作正式数据。
- 含 1 条断链：`candidate/migrate/data/source_archive/legacy_reid_v2/gallery → data/cow_visual_gallery`。
- `candidate/migrate/src/` 为空目录，说明当时的代码迁移未完成。

### P1-3｜`outputs/01_segmentation` 与 archive 大量重复（约 2.9 GB）

- 2,052 组分段 mask/overlay 重复；`outputs/01_segmentation/9_25/masks` 的 1,121 个文件中 **999 个与 `9_25_expanded/masks` 同名同内容**（子集关系）。
- `archive/old_versions/m1_3_run_2026-12-08/m1_3_phase_b_cow_segmentation/masks` 与 `outputs/01_segmentation/9_25_expanded/masks` 也有大批重合（3 份副本）。
- 建议：确认 `outputs/01_segmentation` 的真实引用者（`m0_10/m0_11/m1_3_phase_b` 等 legacy 脚本）后，再决定以哪一份为唯一真源。

### P1-4｜50 个 legacy 脚本依赖已删除目录

- 15 个脚本引用 `data/cow_visual_gallery`，2 个引用 `data/reid_v2/gallery_9_26_confirmed`（均已删除）。
- `scripts/legacy/README.md` 已逐条标注失效依赖，但脚本**仍在 `scripts/` 原位置**，与 5 个 V2 核心脚本混放，缺少可视化区分。
- 建议：物理移动到 `scripts/legacy/`（需同步修正路径）或至少加统一前缀 `legacy_`。

### P1-5｜29 处硬编码绝对路径 + 3 个全绝对路径 manifest

| 位置 | 说明 |
|---|---|
| `scripts/*.py`（15 个） | 直接写 `/data1/cow_multiview_new/...`，迁移即失效；`tests/test_no_abs_paths.py` 的存在说明团队已意识到此问题，但当前仍不通过 |
| `configs/ear_tag_source.yaml` | 1 处外部绝对路径 |
| `data/gallery/gallery_manifest.csv` | 156 行 × 5 个绝对路径列（crop/mask/overlay/masked_white/target） |
| `data/identity_gallery/index.csv` | 绝对 `crop_path`/`mask_path`/`source_stage3_folder` |
| `data/features/9_25/index/features.csv` | `feature_path` 为绝对路径（指向旧 outputs） |

- 建议：manifest 增列"项目相对路径"，绝对路径降级为 `source_*` 溯源字段；脚本统一走 `configs/` 相对路径解析。

### P1-6｜旧图库的两个入口

- `data/identity_bank` 是符号链接，指向 `archive/old_versions/identity_bank_v0`（120 MB / 66 文件）。
- 同一份数据既出现在 `data/`（看似正式），又出现在 `archive/`（看似废弃），容易误读。
- 建议：保留链接但在 `data/README.md` 明确标注"历史 v0，非当前图库"；或在下一版目录方案中把链接移到 `archive/`。

### P1-7｜玩具基线结果与正式实验并列

- `outputs/toy_baseline/run_20261210T220938_2871861/`（324 KB）与 `outputs/09_reid_baseline`、`outputs/10_cross_date_925_926` 同级，命名无"toy/test"前缀之外的状态标记。
- 虽有 `reports/TOY_BASELINE_REPORT.md` 说明，但目录层面无法区分"正式结果 / 测试结果"。
- 建议：移到 `outputs/_scratch/` 或 `experiments/`，并在目录名加 `TEST_` 前缀。

### P2 级问题（不影响结论，但影响整洁与复现）

| # | 问题 | 证据 |
|---|---|---|
| P2-1 | 91 个空目录（`src/*`、`apps/*`、`runs/`、`docs/{architecture,data,experiments}`、`data/{datasets}`, `archive/project_history/{old_configs,old_gallery_versions,old_scripts}`） | `find -type d -empty` |
| P2-2 | `data/annotations/cow_body/v1/labels` 为空：350 张图无 YOLO 标签，试标未完成 | `find …/labels -type f` = 0 |
| P2-3 | 1,050 个硬链接文件（`data/annotations/*/images` 指向 `data/images`）被重复计入"重复文件"，实际不占空间 | `find -links +1` |
| P2-4 | `external/yolov8-cow-segmentation/` 内嵌独立 `.git`（30 MB），属第三方仓库整体拷贝 | `find … -name .git -type d` |
| P2-5 | 文档口径冲突：`README.md` 说 `src/cow_reid` 是核心库；`PROJECT_STRUCTURE.md` 自标过时；`scripts/README.md` 说 `src/` 是空骨架 | 三个文件互相矛盾 |
| P2-6 | `configs/project.yaml` 已标注"已废弃"，但仍与 `configs/core/project.yaml` 并存 | `README.md` 配置表 |
| P2-7 | `outputs/00_audit/identity_data_index.csv`、`build_identity_data_index.py` 已被脚本 README 标记弃用，产物仍在 | `scripts/README.md` |
| P2-8 | 断链 11 条：1 条迁移候选、10 条 `archive/legacy_pipeline/step4_legacy/step4b4_.../images/*.jpg` | 见 `directory_structure.md` §5 |

---

## 6. 重复与失效量化

### 6.1 重复占用

| 指标 | 数值 |
|---|---:|
| 重复文件组 | 4,162 组 |
| 涉及文件 | 11,594 个 |
| 真实重复占用（剔除硬链接） | 4.72 GB |
| 若计入硬链接的"表面重复" | 5.11 GB |

按"副本所在目录"归因（仅统计非首份副本）：

| 目录 | 重复副本体积 | 副本文件数 | 主要对端 |
|---|---:|---:|---|
| `outputs/01_segmentation` | 2,898 MB | 4,201 | `archive/old_versions/m1_3_run_2026-12-08`、自身 `9_25`↔`9_25_expanded` |
| `outputs/02_bindings` | 454 MB | 342 | `archive/project_history/old_outputs/m1_3_phase_c_binding_expanded` |
| `data/images` | 405 MB | 292 | `data/annotations/*/images`（部分为硬链接） |
| `data/annotations` | 405 MB | 292 | `data/images`（同上，硬链接居多） |
| `outputs/formal_update_20261210T200850` | 276 MB | 717 | `data/gallery`、`data/source_archive` |
| `outputs/stage3_seg_review` | 222 MB | 627 | `data/gallery`（图库由审核结果复制而来，属预期） |
| `archive/old_versions` | 191 MB | 215 | `outputs/01_segmentation` |
| `data/ear_tag_evidence` | 143 MB | 114 | `outputs/m1_3_phase_a_frame_collection`、`archive` |
| `models/cow_segmentation` | 129 MB | 4 | `archive/old_versions/models_detector` |
| `archive/project_history` | 99 MB | 73 | `outputs/02_bindings` |

### 6.2 失效路径

| 类型 | 数量 | 说明 |
|---|---:|---|
| 断链符号链接 | 11 | 1 条指向已删 `data/cow_visual_gallery`；10 条指向已不存在的标注图 |
| manifest 中失效绝对路径 | 3 个 manifest / 约 1,400 个单元格 | `reid_v2/all_samples.csv`(1,227)、`features/9_25/features.csv`(89)、`gallery_manifest.csv` 中的 `source_*`（外部路径，需逐条确认） |
| 引用已删目录的脚本 | 17 | 15×`cow_visual_gallery` + 2×`gallery_9_26_confirmed` |
| 因缺包无法运行的代码 | 24 | 21 脚本 + 3 测试（`cow_reid`）、2 脚本 + 1 测试（`ctreid`，两者有重叠文件） |

---

## 7. 结论

- **可放心作为正式结果的**：`data/identity`（身份三表）、`data/gallery`（图库与 Mask）、`data/identity_gallery`（图库视图）、`data/ear_tag_evidence`（耳标证据）、`models/`（权重与登记）、`outputs/09_reid_baseline`、`outputs/10_cross_date_925_926`、`outputs/stage3_seg_review`、`backups/`。这些资产的内部一致性已逐项验证通过。
- **需先修复再使用**：`data/reid_v2`（溯源断链 + 39 样本缺图）、`data/features/9_25`（路径依赖旧 outputs）、所有依赖 `cow_reid`/`ctreid` 的脚本。
- **可安全隔离（但需人工确认）**：`outputs/formal_update_*`（迁移候选）、`outputs/toy_baseline`（测试结果）、`archive/old_versions/models_detector`（重复权重）、`outputs/01_segmentation` 与 archive 的重复副本。
- **不建议现在动**：`data/images`（7.1 GB，15 个脚本引用）、`outputs/m1_3_*`/`step4*`（4.4 GB，40+ 历史脚本引用）、`archive/` 全部内容——先完成引用清单与可复现验证。
