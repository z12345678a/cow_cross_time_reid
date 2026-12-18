# 建议的新目录结构

> 目标：在不破坏现有实验与人工审核记录的前提下，让"数据 / 代码 / 产物 / 归档"边界清晰，身份链唯一可追溯，路径可相对化。
> 本文只是**建议**，不涉及任何实际移动；执行方案见 [migration_plan.md](migration_plan.md)。
> 现状见 [directory_structure.md](directory_structure.md)，问题依据见 [project_file_audit.md](project_file_audit.md)。

---

## 1. 设计原则

| 原则 | 说明 | 对应现存问题 |
|---|---|---|
| 单一真源 | 每类数据只有一个权威位置，其他位置一律用软链接或引用 | `data/identity_bank` vs `archive/old_versions/identity_bank_v0`；`models/` vs `archive/old_versions/models_detector` |
| 生命周期分层 | `raw → interim → processed → derived → outputs` 物理分开，禁止混放 | `data/images`（抽帧）与 `data/gallery`（正式图库）同级 |
| 正式 / 临时分离 | 正式结果、测试结果、迁移候选各自独立顶层 | `outputs/toy_baseline`、`outputs/formal_update_*` 与冻结实验并列 |
| 身份链贯穿 | 任一图/特征/Mask 都能沿 manifest 回溯到 Ear ID 与耳标证据 | `reid_v2` 的 `source_*` 全部失效 |
| 归档只进不出 | 历史资产统一进 `archive/`，并保证可读 | 历史 outputs 与 archive 交叉重复 4.7 GB |
| 路径相对化 | 代码与 manifest 只写项目相对路径，外部根走 `.env`/配置 | 29 处硬编码绝对路径 |
| 代码与入口分离 | 可复用库放 `src/`，命令行入口放 `scripts/` | `src/` 空、全部逻辑堆在 `scripts/` |

---

## 2. 方案 A（推荐，低风险，不重命名现有 data 子目录）

```
cow_cross_time_reid/
├── README.md                     # 项目入口（更新：删除 src/cow_reid 旧描述）
├── PROJECT_STRUCTURE.md          # 移到 docs/archive/ 或删除引用
│
├── data/                         # 只放数据；不再混入运行产物
│   ├── identity/                 # ★ 唯一身份真源（保持现状）
│   │   ├── cow_identity.csv
│   │   ├── identity_observations.csv
│   │   ├── identity_relations.csv
│   │   └── evidence/             # ← 由 ear_tag_evidence + reid_v2/recovery 归位
│   │       ├── 9_25/
│   │       ├── 9_25_expanded/
│   │       └── 9_26_recovery/
│   ├── gallery/                  # ★ 唯一牛体图库（保持现状）
│   │   ├── gallery_manifest.csv  #   相对路径优先，绝对路径降为 source_*
│   │   ├── images/               #   94 样本 × 4 视图
│   │   ├── masks/                #   67 A 级 Mask + 27 未生成标记
│   │   ├── quarantine/           #   隔离区（建议从 source_archive 移回此处）
│   │   └── identity_view/        # ← 由 data/identity_gallery 归位
│   ├── features/                 # 特征库（9_25 / 9_25_expanded，补齐 index）
│   ├── reid_v2/                  # V2 数据集（自包含；source_* 修复后可追溯）
│   │   ├── images/{original_crop,masked_white,masks}/
│   │   ├── manifests/
│   │   ├── configs/
│   │   └── reports/
│   ├── annotations/              # 人工标注（cow_body / cow_body_val）
│   ├── interim/                  # ← 新：可重建中间层
│   │   ├── frames/               #   由 data/images 归位（7.1 GB，可重建）
│   │   └── segmentation/         #   由 outputs/01_segmentation 归位（5.5 GB）
│   ├── manifests/                # 抽帧清单/校验和/数据集登记
│   └── source_archive/           # 跨项目只读软链接 + 隔离快照（保持）
│
├── models/                       # ★ 权重唯一真源
│   ├── registry.yaml
│   ├── ear_tag/
│   ├── cow_segmentation/
│   └── reid/
│
├── external/                     # 第三方（去掉内嵌 .git，保留来源说明）
│   ├── yolov8s-seg.pt
│   └── yolov8-cow-segmentation/  #   删除 .git/30 MB，保留权重与说明
│
├── src/                          # ★ 代码库（当前为空，需恢复/重建）
│   ├── cow_reid/                 #   从 git HEAD 恢复的配置/数据集/IO
│   └── ctreid/                   #   需按调用签名重建（data/ear_tag_registry.py 等）
│
├── scripts/                      # CLI 入口
│   ├── v2/                       #   5 个 V2 核心脚本
│   ├── pipelines/                #   01–07 数据与标注流水线
│   └── legacy/                   #   50 个历史脚本（物理移入，同步修路径）
│
├── configs/                      # 仅保留被读取的 6 个；configs/project.yaml 移 archive
├── tests/
├── experiments/
│
├── outputs/                      # 运行产物：只放"不能/不必重建"的结果
│   ├── 00_audit/                 # 数据资产审计
│   ├── 09_reid_baseline/         # ★ 冻结
│   ├── 10_cross_date_925_926/    # ★ 冻结
│   ├── stage3_seg_review/        # ★ 人工审核源（含 decisions）
│   ├── 02_bindings/              # 历史中间产物（加 _legacy_ 前缀或移 archive）
│   ├── 03_visual_database/
│   └── _scratch/                 # ← 新：toy_baseline、formal_update 候选等临时结果
│       ├── toy_baseline_20261210T220938/
│       └── migration_candidate_20261210T200850/
│
├── archive/                      # 只读归档（保持三分）
│   ├── legacy_pipeline/          #   旧 M0/Step4 流水线
│   ├── old_versions/             #   旧版本运行、旧图库 v0、旧权重副本
│   └── project_history/          #   项目历史（含 temporary_files/）
│
├── docs/
├── reports/                      # 报告 + 审计（含本次 5 份审计文件）
└── backups/                      # 正式数据的时点备份（保持）
```

### 方案 A 的关键动作（全部为"建议"，未执行）

| # | 动作 | 收益 | 风险 |
|---|---|---|---|
| A1 | `data/identity_gallery` → `data/gallery/identity_view` | 图库视图与图库同源，避免"两套图库"误解 | 低：仅 `reports/identity_gallery_viewer/viewer_data.js` 与 README 引用 |
| A2 | `data/ear_tag_evidence` → `data/identity/evidence` | 耳标证据归入身份域 | 低：脚本引用需同步 |
| A3 | `data/images` → `data/interim/frames` | 明确"可重建中间层" | 中：15 个脚本引用 |
| A4 | `outputs/01_segmentation` → `data/interim/segmentation` | 与"正式产物"分离 | 中：27 个脚本引用 |
| A5 | `outputs/toy_baseline`、`outputs/formal_update_*` → `outputs/_scratch/` | 正式/临时一眼可分 | 低：无下游依赖 |
| A6 | `data/identity_bank` 软链接移入 `archive/project_history/` | 消除 `data/` 内的废弃入口 | 低 |
| A7 | `scripts/` 按 `v2 / pipelines / legacy` 分区 | 入口清晰 | 中：脚本内相对路径需统一改为项目根解析 |
| A8 | manifest 增加相对路径列 | 可搬迁、可跨机 | 低（只增列） |

> 方案 A 刻意**不重命名** `identity/`、`gallery/`、`features/`、`reid_v2/` 四个已稳定的 V2 目录——它们是 2026-12-10 迁移的成果，重命名收益低于风险。

---

## 3. 方案 B（标准化，彻底，但需大范围改路径）

若后续要长期扩展（多日期、多相机、多人协作），建议升级为带生命周期编号的结构：

```
data/
├── 00_raw/            # videos（软链接）+ frames（抽帧）
├── 01_annotations/    # 人工标注真值
├── 02_identity/       # 身份三表 + 耳标证据（9_25 / 9_25_expanded / 9_26）
├── 03_gallery/        # 图库 + Mask + quarantine + identity_view
├── 04_features/       # 特征库（每次重算一个 features_v<N>/ + CHECKSUMS）
├── 05_datasets/       # 训练/评估数据集（reid_v2 → datasets/reid_v2）
├── 06_manifests/      # 抽样清单、校验和、数据集登记
└── 99_source_archive/ # 跨项目只读链接
```

优点：编号即顺序，新人无需读文档即可判断"哪层是原始、哪层是加工"。
代价：`gallery_manifest.csv`、`features/*/index`、`reid_v2/manifests` 及 20+ 脚本的路径需同步改写，且必须重新跑一次全链路校验。
**建议：先在方案 A 完成 P0 修复与临时区隔离，等 ReID 训练正式启动、目录再稳定一轮后，再考虑方案 B。**

---

## 4. 目录职责规范（建议写入 `docs/工程规范.md`）

| 目录 | 允许放 | 禁止放 |
|---|---|---|
| `data/identity` | 身份三表、耳标证据、锚点清单 | 模型、特征、临时图 |
| `data/gallery` | 图库清单、裁剪、Mask、隔离区、视图 | 特征、训练日志 |
| `data/features` | npz + index + 校验和 | 图像副本 |
| `data/reid_v2` | 数据集图像、清单、预处理配置、构建报告 | 模型权重、训练日志 |
| `data/interim` | 抽帧、分割中间结果等**可重建**数据 | 人工审核结论 |
| `outputs/*`（冻结） | 模型、指标、预测、日志、证据帧 | 原始数据副本 |
| `outputs/_scratch` | 玩具实验、迁移候选、一次性验证 | 正式论文结果 |
| `archive/` | 旧版本完整快照 | 正在使用的数据 |
| `models/` | 权重 + `registry.yaml` | 数据 |

命名规范建议：

1. 目录：`snake_case`，数据集带版本 `_v2`/`_expanded`。
2. 样本 ID：`<date_label>_<ear_id>_t<track:05d>_f<frame:07d>[_i<instance>]`（沿用图库现有格式）。
3. observation：`YYYY-MM-DD_<ear_id>`（图库与身份视图统一，**不要再混用 `2025-09-25-9_0770` 与 `2025-09-25_0770` 两种连字符**）。
4. 运行目录：`run_<YYYYMMDDTHHMMSS>_<pid>`，与 `experiments/` 登记表一一对应。
5. 状态前缀：正式结果不加前缀；测试用 `test_`；候选迁移用 `candidate_`；历史用 `legacy_`。

---

## 5. 建议保留的"历史包袱"（本次不动）

| 对象 | 原因 |
|---|---|
| `data/images/`（7.1 GB） | 15 个脚本仍引用，且是标注工作区的硬链接源 |
| `outputs/m1_3_*`、`outputs/step4*`（约 4.4 GB） | 40+ 历史脚本引用，删除会破坏复现链 |
| `archive/` 全部 | 历史实验与人工审核记录，按项目规则不得清理 |
| `outputs/01_segmentation`、`outputs/02_bindings`、`outputs/03_visual_database` | 被 9_25 特征与图库脚本引用 |
| `external/yolov8-cow-segmentation/` 全套 | 第三方来源与原始训练配置，去掉 `.git` 即可 |
| `data/features/9_25` 的旧 `feature_path` | 由 `outputs/m1_3_phase_d_visual_database` 支撑，需与 A8 一起处理 |
