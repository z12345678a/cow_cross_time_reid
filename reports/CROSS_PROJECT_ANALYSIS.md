# CowCrossTime-ReID 跨项目解析报告

> 文档版本：v1.1（口径修正版）
> 生成时间：2026-12-10
> 涵盖项目：`cow_ear_tag_detection/`（耳标）+ `cow_cross_time_reid/`（ReID）
> 用途：两个项目的**总档案与总览基准**，后续工作在此文档上增量更新，不再反复从头梳理。
>
> **快照声明**：本文中的目录、文件数量、脚本状态均为 2026-12-10 解析时的记录，不等于服务器当前实时状态；涉及删除/归档前必须重新核对。

---

## 一、总体路线（5 步北极星）

```
① 耳标检测+OCR
   ↓ 读取 Ear ID
② 耳标人工审核 → 可信身份观察（observation）
   ↓ Ear ID 作为锚点
③ 奶牛检测+分割 → 牛体裁剪
   ↓ 牛体与耳标关联（mask_contains / bbox_contains / nearest）
④ 牛体视觉人工审核 → 可信奶牛视觉图（gallery）
   ↓ 按 observation 归组
⑤ ReID 特征提取+跨日期识别
   ├── Ear ID 存在 → 强锚点，训练 gallery
   └── 新视频 → 检测分割 → 特征提取 → 图库匹配 → 返回 Ear ID 或 UNKNOWN
```

**核心原则**：
- Ear ID 是身份登记锚点，但跨日期同号不自动合并。
- Track ID 不是奶牛身份，只是单视频内临时编号。
- 没有耳标证据或审核确认的牛体图不进图库。
- 94 张可用图目前只够做**图库完善与流程验证**，不足以直接训练最终 ReID 模型。

**身份权威链（从高到低）**：

1. **人工审核 decisions**（`ear_tag_review_925/926_decisions.csv`、`cow_seg_review_decisions.csv`）——唯一可直接决定身份的证据。
2. **V2 统一身份表与图库清单**（`identity_observations.csv`、`gallery_manifest.csv`）——系统运行时唯一读取入口。
3. **旧 `identity_registry.csv`**——仅历史参考，**不能覆盖新审核结论**；两者不一致时以 decisions 为准。
4. **OCR 原始读数 / Track ID**——只是候选线索，不构成身份。

---

## 二、项目分工

| 项目 | 职责 | 当前大小 | 目录位置 |
|---|---|---:|---|
| **cow_ear_tag_detection** | 身份从哪里来 | 25G | `/data1/cow_multiview_new/cow_ear_tag_detection/` |
| **cow_cross_time_reid** | 如何学习和记住这头奶牛 | 21G | `/data1/cow_multiview_new/cow_cross_time_reid/` |

两者通过 **统一身份接口** 协作：

```
cow_ear_tag_detection/ear_id_candidates/identity_review/decisions/
  ├── ear_tag_review_925_decisions.csv
  ├── ear_tag_review_926_decisions.csv
  ├── ear_tag_review_925_identity_map.csv
  ├── identity_registry_before_review.csv
  └── cow_seg_review_decisions.csv

       ↓ V2 迁移脚本读取

cow_cross_time_reid/data/identity/
  ├── cow_identity.csv              (42 行，身份档案占位表；cow_id 全留空，不代表 42 头已确认奶牛)
  ├── identity_observations.csv      (46 行，日期级身份观察)
  └── identity_relations.csv         (6 行，全部 UNKNOWN)

cow_cross_time_reid/data/gallery/
  └── gallery_manifest.csv          (156 行，94 可用 + 62 隔离)
```

---

## 三、cow_ear_tag_detection 解析（25G）

### 3.1 核心结构

```
cow_ear_tag_detection/
├── raw_videos/          9.3G    7 个原始 mp4（9_25 ~ 11_3）—— 唯一不可删的原始资产
├── frames/              7.1G    所有视频抽帧（9_25~11_3）—— 抽帧中间产物
├── datasets/ear_tag_v1/ 7.1G    YOLO 耳标检测训练数据 —— 模型训练资产
├── runs/detect/          28M    YOLOv8 耳标检测训练输出 —— 训练权重 best.pt 在这里
├── weights/              4K     空目录（权重在 runs/detect/runs/ear_tag_v1/weights/）
├── candidate_pool/       24M    耳标轨迹池（9_25 510 条 / 9_26 510 条）
│                                每条轨迹含 ocr_results.json + 代表帧
├── ear_id_candidates/   599M    阶段 1-2 核心产物
│   ├── 9_25/              988K   16 个已确认编号目录
│   ├── 9_26/              597M   46 个编号目录 + full_inspection + identity_registration
│   ├── shared/            92K    identity_registry.csv（62 行跨日期注册表）
│   └── identity_review/  500K    9_25/9_26 审核页面与 decisions
└── scripts/              220K    13 个脚本
```

### 3.2 scripts/ 清单（按阶段归类）

| 阶段 | 脚本 | 作用 | 状态 |
|---|---|---|---|
| 数据准备 | `01_check_data.py`, `02_build_dataset.py` | 构造 YOLO 耳标检测训练集 | 训练资产保留 |
| 推理主流程 | `03_pipeline_track_ocr.py` | 耳标检测 + ByteTrack 跟踪 + OCR | **核心入口** |
| 聚合 | `04_merge_by_ear_id.py` | 轨迹合并成 Ear ID 候选 | **核心入口** |
| 重构工具 | `08_refactor.py` | 中间版本代码 | 待标记 legacy（不删除） |
| 9_26 专项 | `run_9_26.py`, `reextract_9_26.py`, `gen_confirmed_manifest.py`, `build_9_26_root_gallery.py` | 9_26 数据专项脚本 | 待标记 legacy（不删除） |
| 审核页面 | `build_review_panel.py`, `build_925_review_ui.py` | 生成 HTML 审核页 | 保留复用 |
| 伪标签 | `pseudo_label.py` | 自训练 | 保留 |
| 校验 | `validate_925_review_decisions.py` | 审核结果校验 | 保留 |

### 3.3 关键数据产物

| 产物 | 位置 | 内容 | 状态 |
|---|---|---|---|
| 原始视频 | `raw_videos/*.mp4` | 7 个 mp4 | **不可删** |
| 轨迹池 | `candidate_pool/9_{25,26}/track_*/ocr_results.json` | 1020 条轨迹投票 | 活在用 |
| 9_25 已确认清单 | `ear_id_candidates/9_25/confirmed_ear_ids.csv` | 15 个编号（V2 审核新增 4 个未回写） | **需回写** |
| 9_26 清单 | `ear_id_candidates/9_26/ear_id_manifest.csv` + `full_inspection/` | 完整检测+证据 | 活在用 |
| 注册表 | `ear_id_candidates/shared/identity_registry.csv` | 62 行跨日期（含旧确认） | **需更新**（V2 新增 9_25 的 0830/0854/0864/0877 未进） |
| 审核 decisions | `ear_id_candidates/identity_review/decisions/*.csv` | 9_25/9_26 审核结论 | 活在用，V2 迁移源 |
| YOLO 权重 | `runs/detect/runs/ear_tag_v1/yolov8n_1920_b4/weights/{best,last}.pt` | 6.2M | **不可删** |

### 3.4 候选清理/更新

| 动作 | 目标 | 大小 | 风险 |
|---|---|---:|---|
| ✅ **已清** | `scripts/__pycache__/`、`ear_id_candidates/shared/__pycache__/` | ~66K | 零 |
| 📌 **保留** | `raw_videos/`（9.3G 原始视频） | 9.3G | 核心资产 |
| 📌 **保留** | `datasets/ear_tag_v1/`（7.1G 训练数据） | 7.1G | 模型资产 |
| 📌 **保留** | `runs/detect/`（训练权重） | 28M | 不可删 |
| ⏸️ **暂缓删除** | `frames/`（7.1G 抽帧中间产物） | 7.1G | 多个历史脚本仍有路径引用，且是可从原始视频重建的中间层；先做依赖确认与可复现验证 |
| ⏸️ **暂缓删除** | `project_tree.txt`（805 行过时目录快照） | 27K | 过时但无成本，等目录稳定后再处理 |
| 🔧 **需更新** | `confirmed_ear_ids.csv`、`identity_registry.csv` | - | V2 新增的 4 个 9_25 身份未回写；**以审核 decisions 为准** |
| 🔧 **待评估** | 9_26 专项脚本（`run_9_26.py` 等） | - | 完成使命，但可能被历史复现引用；先标记 legacy，不删除 |
| ✅ **已清** | `ear_id_candidates/gallery/` 旧对比页面（编号为审核前 OCR 原始值） | 8.3M | 已被 V2 审核页与 decisions 替代，无脚本依赖；109 个文件已删除 |
| ⏸️ **暂缓删除** | `weights/` 空目录 | 0 | 无成本，保留 |

---

## 四、cow_cross_time_reid 解析（21G）

### 4.1 V2.0 目录结构（新）

```
cow_cross_time_reid/
├── data/
│   ├── identity/          ← 统一身份表（V2 新建，活在用）
│   │   ├── cow_identity.csv                 (42 个出现过的 ear_id，占位表)
│   │   ├── identity_observations.csv        (46 行)
│   │   └── identity_relations.csv           (6 行，全 UNKNOWN)
│   ├── gallery/           ← 统一图库（V2 新建，活在用）
│   │   ├── images/{observation_id}/{image_id}/cow_crop.jpg
│   │   ├── masks/{observation_id}/{image_id}/binary_mask.png（仅 A 级）
│   │   ├── gallery_manifest.csv             (156 行)
│   │   └── quarantine/  ← 有干扰 + 丢弃 隔离保存
│   ├── source_archive/    ← V2 新建，软链回旧资产
│   │   ├── ear_tag/ → cow_ear_tag_detection 相关目录
│   │   ├── stage3_segmentation/ → outputs/stage3_seg_review + quarantine 软链源
│   │   └── legacy_reid_v2/ → data/reid_v2/manifests + data/cow_visual_gallery
│   ├── datasets/          ← 空（V2 骨架）
│   ├── features/          ← 空（V2 骨架）
│   ├── raw/               ← 空（V2 骨架）
│   ├── annotations/       ← 538M 人工标注（活在用）
│   ├── cow_visual_gallery/ ← 旧图库（已软链；暂缓删除，先依赖确认）
│   ├── images/            ← 7.1G 早期抽帧（暂缓删除，先依赖确认）
│   ├── manifests/         ← 2.6M 早期清单（暂缓删除，先依赖确认）
│   ├── ear_tag_evidence/  ← 276M 早期耳标证据（暂缓删除，先依赖确认）
│   ├── identity_bank/     ← 软链到 archive
│   └── reid_v2/           ← 旧 v2 目录（28K，已软链；暂缓删除）
├── outputs/               ← 历史流水线产物（15G+）
│   ├── 00_audit/          ← V2 审计产物（活在用）
│   ├── stage3_seg_review/ ← V2 分割审核产物（活在用）
│   └── m1_3_*/step4*/0*/  ← 早期流水线（暂缓删除，先依赖确认与可复现验证）
├── archive/                ← 旧版本归档（已在这）
├── scripts/                ← **实际执行入口**（50+ 脚本，历史 + V2）
├── src/{7 子目录}/         ← V2 骨架，全部空（待代码迁移）
├── apps/{3 子目录}/        ← V2 骨架，全部空（待页面迁移）
├── docs/{3 子目录}/        ← V2 骨架，全部空
├── configs/                ← 5 个 YAML 配置
├── models/                 ← 模型权重（不在仓库）
├── reports/                ← V2 迁移报告已在这
├── PROJECT_STRUCTURE.md    ← 9 月 9 日旧文档，过时
└── README.md               ← 项目说明
```

### 4.2 关键产物一览

| 产物 | 位置 | 行数/数量 | 状态 |
|---|---|---:|---|
| 身份档案占位表 | `data/identity/cow_identity.csv` | 42 个 ear_id | 占位表，**不代表 42 头已确认奶牛** |
| 身份观察 | `data/identity/identity_observations.csv` | 46 | 活在用 |
| 跨日期关系 | `data/identity/identity_relations.csv` | 6（全 UNKNOWN） | 活在用，待花纹比对 |
| Gallery manifest | `data/gallery/gallery_manifest.csv` | 156 | 活在用 |
| 可用 A+B 图 | `data/gallery/images/` | **94** | 活在用 |
| A 级二值 Mask | `data/gallery/masks/` | 67 | 活在用 |
| 隔离有干扰 | `data/gallery/quarantine/interference/` | 21 | 隔离，不入训练 |
| 隔离丢弃 | `data/gallery/quarantine/identity_mismatch/` | 41 | 隔离，不入训练 |
| P1 审计 | `outputs/00_audit/v2_migration/*.csv` | 5 份 | 活在用 |
| 阶段3 分割审核 | `outputs/stage3_seg_review/` | 225M | 活在用 |
| V2 迁移脚本 | `scripts/v2_migrate_data.py` | - | 可重跑 |
| V2 审计脚本 | `scripts/audit_v2_data_assets.py` | - | 可重跑 |

### 4.3 scripts/ 现状（65 个脚本）

**V2 活在用**（7 个）：
- `audit_v2_data_assets.py`、`v2_migrate_data.py`
- `validate_seg_review_decisions.py`
- `build_identity_data_index.py`
- `build_segmentation_review.py`（已加 `--page-only`）
- `v2_gallery_stats.py`（图库分布统计）
- （审核页生成脚本由耳标项目负责）

**M1/M1.3 早期流水线**（40+ 个）：
- `m0_01~26_*`、`m1_3_*`、`build_926_*`、`build_*_gallery`、`evaluate_*`、`improve_*`、`00_*`
- **作用**：9 月 ~ 12 月上旬的探索流水线，全部输出已归档在 `archive/` 或 `outputs/` 历史目录
- **建议**：归档到 `scripts/legacy/`，不动内容只挪位置

**训练脚本**（2 个）：
- `train_reid_baseline.py`（旧基线）
- `build_reid_v2_dataset.py`（旧 ReID v2 数据构建）

### 4.4 候选清理/更新

| 动作 | 目标 | 大小 | 风险 |
|---|---|---:|---|
| ✅ **已清** | `scripts/__pycache__/`、`tests/__pycache__/`、`runs/segment/`、`logs/` | ~500K | 零 |
| 📌 **保留** | `data/identity/`、`data/gallery/`、`data/source_archive/`、`outputs/00_audit/`、`outputs/stage3_seg_review/` | - | 核心资产 |
| ⏸️ **暂缓删除** | `outputs/` 下 16 个早期流水线目录（15G+） | 15G | 已确认被 `m0_*`、`m1_3_*`、`00_reorganize_project.py` 等 40+ 历史脚本引用；先完成依赖确认和原始视频可复现验证，再决定是否归档 |
| ⏸️ **暂缓删除** | `data/images/`、`data/cow_visual_gallery/`、`data/manifests/`、`data/ear_tag_evidence/`、`data/features/` | 8G+ | V2 已覆盖，但历史脚本仍引用；先依赖确认 |
| ⏸️ **暂缓删除** | `data/reid_v2/` 旧目录 | 28K | 已软链；保留可追溯 |
| 🔧 **建议** | `scripts/` 下 40+ 历史流水线脚本标记为 legacy | - | 只加标记或挪到 `scripts/legacy/`，不删除、不改内容 |
| 🔧 **建议** | V2 scaffold（`src/*`、`apps/*`、`docs/*`）要么填充要么暂留 | 0 | 空目录，作为后续代码迁移骨架 |
| ⏸️ **暂缓删除** | `PROJECT_STRUCTURE.md`（过时） | 12K | 被本文替代，但保留历史记录 |

### 4.5 依赖确认结果（2026-12-10）

| 待清理对象 | 引用情况 | 结论 |
|---|---|---|
| `cow_ear_tag_detection/frames/` | 被 `01_check_data.py`、`02_build_dataset.py`、`pseudo_label.py` 直接引用；`03_pipeline_track_ocr.py` 的输入约定也基于抽帧 | **暂不删除** |
| ReID `data/images/`、`data/cow_visual_gallery/` | 20 个脚本引用（含 `train_reid_baseline.py`、`build_reid_manifests.py`、`build_identity_data_index.py`） | **暂不删除** |
| ReID 历史 `outputs/01_segmentation` 等 | 27 个脚本引用（`m0_*`、`m1_3_*`、`00_reorganize_project.py` 等） | **暂不删除** |
| 原始视频可重建性 | `raw_videos/9_25.mp4`、`9_26.mp4` 存在；对应 frames 分别为 683 / 688 张 | 理论可重建，但抽帧参数需从 `01_import_frames.py` 确认后再验证 |

**结论**：本轮不做任何历史目录的物理移动或删除。若后续要归档，必须先产出完整引用清单、dry-run 结果和从原始视频重建的验证记录。

---

## 五、跨项目数据流

```
┌─ cow_ear_tag_detection ─────────────────────────────────────┐
│                                                              │
│  raw_videos/9_25.mp4 ──→ 03_pipeline_track_ocr.py ──→       │
│                         candidate_pool/9_25/track_*/         │
│                                                              │
│                         04_merge_by_ear_id.py ──→           │
│                         ear_id_candidates/9_25/<id>/        │
│                                                              │
│                         identity_review/9_25/index.html      │
│                         identity_review/9_26/index.html      │
│                         ↑ 人工审核页面（同模板，活在）         │
│                                                              │
│  ↓ 审核结果导出 CSV                                          │
│  decisions/ear_tag_review_925_decisions.csv                  │
│                                                              │
│  9_26 同上                                                    │
└─────────────────────────────────────┬────────────────────────┘
                                      │ 审核 CSV
                                      ↓
┌─ cow_cross_time_reid ────────────────────────────────────────┐
│                                                               │
│  0) audit_v2_data_assets.py （只读审计 2 项目 → 5 份 CSV）    │
│                                                               │
│  1) 奶牛检测+分割 → outputs/stage3_seg_review/instances.csv  │
│                                                               │
│     人工审核页面 → decisions/cow_seg_review_decisions.csv     │
│                                                               │
│  2) v2_migrate_data.py 读取审计 CSV + 审核 CSV                │
│       → data/identity/{obs,rel,cow}.csv                      │
│       → data/gallery/{manifest,images,masks}/                 │
│       → data/gallery/quarantine/{interference,identity_mismatch}/│
│                                                               │
│  3) features/ （待 ReID 模型填充）                             │
│                                                               │
│  4) 新视频输入 → 检测分割 → gallery_manifest 匹配 → Ear ID    │
│                                                               │
│  5) 跨日期 Query = gallery_manifest 中不同 video_date 的条目  │
│                                                               │
└───────────────────────────────────────────────────────────────┘
```

---

## 六、当前数据完整性（V2 已确认）

| 指标 | 数值 |
|---|---:|
| 保留身份（日期级） | **46**（9_25:19, 9_26:27） |
| 跨日期同号 | 4（0696/0699/0770/0795），**全部 UNKNOWN** |
| 编号碰撞 | 2（0627、0678），**全部 UNKNOWN** |
| 分割实例 | 156 |
| 可用牛体图（A+B） | **94**（A67 + B27） |
| 隔离有干扰 | 21 |
| 隔离身份错配 | 41 |
| 零可用身份 | **8**（9_25:0675/0696/0864/0877, 9_26:0574/0630/0640/0650） |
| 待复核候选 | 9（9_26 的 0715/0730/0739/0741/0856/0904/2873/5771/6352） |
| Gallery manifest 总条目 | 156 |
| crop SHA256 校验 | **156/156 通过** |
| 跨日期关系 | **6 条，relation_type 全 UNKNOWN** |

### 6.1 逐 observation 可用图分布（训练可行性依据）

| 每个 observation 可用图数 | observation 数量 |
|---|---:|
| 0 张 | 8 |
| 1 张 | 10 |
| 2 张 | 10 |
| 3 张 | 8 |
| 4 张及以上 | 10 |
| 合计 | 46 |

- 94 张图分布在 **38 个 observation、35 个不同 ear_id**。
- 9_25：38 张 / 15 个 observation；9_26：56 张 / 23 个 observation。
- **10 个 observation 只有 1 张图**，无法做同一头牛内部的训练/验证划分。
- 只有 0696、0699、0770、0795 四个编号同时出现在两个日期，且关系全部 UNKNOWN。

**结论：当前样本量只够做图库完善、流程验证和相似度辅助比对，不足以训练最终 ReID 模型。**

---

## 七、未解决问题（按优先级）

| # | 问题 | 影响 | 建议 |
|---|---|---|---|
| 1 | **8 个零可用身份无牛体图** | 图库缺 8 头奶牛的视觉证据 | 补采视频段 → 重新取帧 → 重跑分割 → 人工审核 |
| 2 | **2 个编号碰撞（0627/0678）** | 可能把不同奶牛误当同号 | 用 ReID 模型做花纹比对，或保留 UNKNOWN 加人工确认 |
| 3 | **9 个 9_26 待定候选未入图库** | 图库缺 9 头 | 耳标审核页补审后重跑 `v2_migrate_data.py` |
| 4 | **0574 轨迹不可复现**（track_01133 不在 candidate_pool） | 无法补采该身份 | 回查 `full_inspection/` 或原视频帧 |
| 5 | **20 个身份的耳标证据轨迹丢失**（candidate_pool 已重排） | 耳标编号溯源断裂 | 阶段3 裁剪图已经过人工审核，迁移链以它为准即可 |
| 6 | **V2 旧 registry 未更新**（0830/0854/0864/0877 未回写） | 跨项目 registry 不一致 | 耳标项目 `identity_registry.csv` 补 4 行 |
| 7 | **V2 scaffold 空目录**（src/apps/docs） | 误导 | 要么逐步填充要么先删除 |
| 8 | **B 级无正式 Mask** | 27 张图没有二值 Mask | 如果 ReID 训练需要 Mask，用 SAM 重生成 |
| 9 | **Gallery 样本量偏小**（94 张，35 个编号，10 个 observation 仅 1 张） | 不足以训练稳定 ReID | 先补采、补审、做训练前置检查，暂不训练最终模型 |

### 7.1 训练前置检查（当前必须做，暂不训练）

在进入 ReID 训练前，必须逐项通过：

1. **身份关联检查**
   - 46 个 observation 中 8 个零可用，需确认是否补采。
   - 2 个编号碰撞（0627/0678）与 4 个跨日期同号（0696/0699/0770/0795）保持 UNKNOWN，不得当作正样本对。
2. **样本独立性检查**
   - 同一 observation 的 2-4 张图可能来自同一段视频、同一轨迹，不能简单随机划分训练/验证。
   - 必须按 **observation_id 分组划分**，禁止同一 observation 的图片同时出现在训练和验证集。
3. **训练/验证/查询划分**
   - 训练：9_25 + 9_26 的部分身份。
   - 验证：留出部分 observation 做闭环验证。
   - 查询：跨日期同号（目前仅 4 个编号）目前只能做**弱验证**，不能作为最终指标。
4. **图库版本与哈希**
   - 训练前冻结 `gallery_manifest.csv` 版本号，并记录文件 SHA256。
   - 任何补采/补审后必须升版本，不能覆盖旧版本。

### 7.2 相似度的定位

**ReID 相似度只能作为辅助证据，不能单独证明是同一头牛。**

- 相似度高 → 进入候选，仍需 Ear ID、日期、人工审核或花纹证据交叉确认。
- 相似度低 → 可以帮助排除，但也不能单独判 DIFFERENT_COW。
- 跨日期关系最终写回 `identity_relations.csv` 时，`relation_type` 仍只允许 SAME_COW / DIFFERENT_COW / UNKNOWN；没有充分证据一律 UNKNOWN。
- 任何自动相似度结果都必须附带：模型版本、图库版本、top-k 分数、阈值、人工复核状态。

---

## 八、最终系统运行方式（输入 → Ear ID）

### 8.1 推理流程

```text
新视频 / 单张图片
   ↓
① 奶牛检测 + 实例分割
   ↓
② 牛体裁剪 + 质量门控（模糊、遮挡、多牛干扰、裁切不完整）
   ↓
③ ReID 特征提取（固定模型版本）
   ↓
④ 与正式图库特征库匹配（gallery_manifest 中 train_gallery_candidate）
   ↓
⑤ 计算 top-k 相似度
   ↓
⑥ 阈值判定
   ├── 达到接受阈值，且 top-1 与 top-2 间隔足够
   │      → 返回 Ear ID + 匹配证据
   └── 否则
          → 返回 UNKNOWN + 候选列表 + 低置信标记
```

### 8.2 判定策略

- **双阈值**：`T_accept`（高置信接受）与 `T_reject`（低置信拒绝）；中间区间一律 UNKNOWN。
- **top-1 / top-2 margin**：即使 top-1 过阈值，若与 top-2 太接近，仍返回 UNKNOWN，避免相似花纹误判。
- **阈值只能在校准集上确定**，不能根据测试结果反复回调；跨日期场景单独校准。
- **UNKNOWN 不是失败**：进入待确认池，人工确认后可反哺图库，但必须生成新图库版本，不能覆盖旧版本。
- **耳标不是必需输入**：新视频没有耳标时，系统仍走视觉匹配；有耳标时只作为额外证据。

### 8.3 每次识别必须留痕

| 字段 | 说明 |
|---|---|
| `query_id` | 本次查询唯一 ID |
| `video_id` / `frame_id` | 来源视频与帧号 |
| `crop_path` | 牛体裁剪图路径 |
| `model_name` / `model_version` / `model_sha256` | 模型标识与哈希 |
| `gallery_version` / `gallery_sha256` | 图库版本与清单哈希 |
| `topk_ids` / `topk_scores` | top-k 候选及相似度 |
| `margin` | top-1 与 top-2 差值 |
| `threshold_used` | 本次使用的阈值 |
| `decision` | Ear ID 或 UNKNOWN |
| `review_status` | 自动 / 人工复核状态 |
| `created_at` | 时间戳 |

建议输出到 `outputs/inference/<date>/<run_id>/predictions.csv`，并保留对应裁剪图，便于复现和审计。

---

## 九、项目状态看板（三状态）

### 已完成

| 事项 | 证据 |
|---|---|
| 耳标检测 + OCR + 轨迹聚合 | 9_25/9_26 candidate_pool、ear_id_candidates |
| 耳标人工审核 | decisions CSV、审核 HTML |
| 阶段3 数据审计 | `outputs/00_audit/v2_migration/` 5 份报告 |
| V2 图库迁移 | `data/identity/`、`data/gallery/`、gallery_manifest 156 行 |
| 推理流程设计 | 本文第八节 |

### 正在完善

| 事项 | 当前状态 |
|---|---|
| 身份关系确认 | 6 条跨日期关系全部 UNKNOWN |
| 零可用身份补充 | 8 个 observation 无可用图 |
| 图库质量与样本独立性 | 94 张图，10 个 observation 仅 1 张 |
| 代码结构整理 | `scripts/` 实际承载，`src/` 仍是空骨架 |

### 尚未完成

| 事项 | 前置条件 |
|---|---|
| 正式 ReID 模型训练 | 补采 + 训练前置检查通过 + 图库版本冻结 |
| 跨日期识别验证 | 需更多跨日期同号样本和人工确认关系 |
| 阈值校准 | 需独立校准集 |
| 完整系统部署 | 需推理留痕与审核接口稳定 |

---

## 十、V2 scaffold 空目录处理

V2 迁移时我创建了这些目录但未迁入代码：

```
src/{detection,segmentation,tracking,identity,gallery,reid,evaluation}/   全空
apps/{ear_tag_review,cow_visual_review,gallery_manager}/                   全空
docs/{architecture,experiments,data}/                                      全空
```

**建议**：
- **暂不删**，作为 V2 代码迁移的骨架。
- 当前 `scripts/` 目录实际承载所有代码（50+ 脚本），`src/` 是空占位。
- 当开始用 V2 目录结构重构代码时再填充；期间可以在 README 里注明"当前主入口是 scripts/"。

---

## 十一、下一步建议（按 5 步路线，暂不训练）

1. **先做依赖确认，不删除任何东西**
   - 确认 `frames/`（7.1G）和 `outputs/` 历史流水线（15G+）被哪些脚本引用。
   - 验证能否从 `raw_videos/` 完整重建抽帧和关键产物。
   - 确认前只标记、不移动、不删除。
2. **回写 registry**：以审核 decisions 为准，补 0830/0854/0864/0877 4 行；不一致时 decisions 优先。
3. **补采 8 个零可用身份**：先从 0675 开始（9_25 强身份但 4 帧全被丢弃）。
4. **补审 9_26 待定候选**（0715/0730/0739/0741/0856/0904/2873/5771/6352）。
5. **做训练前置检查**（见 7.1）：身份关联、样本独立性、按 observation 分组划分、图库版本冻结。
6. **复查图库质量**：A 级二值 Mask 质量、B 级裁剪完整性、有干扰隔离是否正确。
7. **标记 legacy**：历史脚本/目录加标记或挪到 `scripts/legacy/`，不删除、不改内容。
8. **相似度辅助比对**：对 6 条 UNKNOWN 关系输出相似度矩阵，仅作辅助证据，人工确认后才写 SAME_COW / DIFFERENT_COW。
9. **ReID 训练暂缓**：等第 1-8 步完成、样本量补充到可支撑分组划分后，再启动正式训练。

---

*报告结束。本次只做口径修正与流程补充，未删除、未移动任何原始资产；所有迁移都有 source_archive/ 软链可追溯。*
