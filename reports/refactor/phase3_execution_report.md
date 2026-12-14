# Phase 3 执行报告 — CowCrossTime-ReID 收尾与开源准备

**执行日期**: 2026-12-14
**前置**: Phase 2 已完成（35 passed, 1 pre-existing fail）
**结果**: 36 passed, **0 failed — 全绿**

---

## 总体增量

| 指标 | Phase 2 后 | Phase 3 后 | 变化 |
|---|---|---|---|
| **pytest** | 35 passed, 1 failed | **36 passed, 0 failed** | ✅ 全绿 |
| **scripts/ 脚本数** | 24 | **20** | -4（归档 D/C 类） |
| **gallery_manifest 绝对路径单元格** | 1159 | **0 项目内 / 156 跨项目保留** | 清零项目内 |
| **registry.yaml path_base** | `models/`（含语义偏差） | `""`（项目根） | 语义对齐 |
| **开源文件** | 无 | LICENSE + pyproject.toml | 新增 |
| **备份** | 0 | 1（manifest） | 可恢复 |

---

## P3-1 · scripts D/C 归档 ✅

### 归档的 4 个脚本

| 分类 | 脚本 | 目标目录 | 引用面 |
|---|---|---|---|
| D | `_execute_cleanup.py` | `archive/scripts_phase3_dc/` | 仅 test_no_abs_paths 的 allowlist |
| D | `_generate_cleanup_manifest.py` | 同上 | 仅 test_no_abs_paths 的 allowlist |
| D | `build_identity_data_index.py` | 同上 | 仅 README 文档（自标记 DEPRECATED） |
| C | `review_weak_ids.py` | 同上 | 仅 scripts/README.md 文档引用 |

### 同步修改

- `tests/test_no_abs_paths.py` LEGACY_ALLOWLIST 删除 2 条（已归档的 D 类脚本）
- pytest `test_allowlist_files_still_exist` — 通过（删除后清单正确）

### 归档证据

```
archive/scripts_phase3_dc/
├── _execute_cleanup.py          1.6K
├── _generate_cleanup_manifest.py 13.7K
├── build_identity_data_index.py  1.2K
└── review_weak_ids.py           10.9K
```

### scripts/ 剩余 20 个

| 类别 | 数量 | 脚本 |
|---|---|---|
| A 主线（图库 + ReID） | 4 | build_926_confirmed_gallery, build_reid_v2_dataset, evaluate_925_expanded, evaluate_926_cross_date |
| B 主线支撑 | 16 | 全部剩余 build_/improve_/recover_/validate_/v2_* /toy_baseline/train_reid |

---

## P3-2 · gallery_manifest.csv 路径相对化 ✅

### 备份

```
SHA256(前): f911a90d...3f39460db2b98e2
备份文件: data/gallery/gallery_manifest.csv.bak_p3_20261214_162522
大小: 208K
```

### 转换结果

| 指标 | 数值 |
|---|---|
| 总行数 | 156 |
| 总字段数 | 32 |
| **转为相对路径的单元格** | **1159**（每行 7-8 列项目内绝对路径） |
| **保留的跨项目绝对路径** | **156**（每行 1 列，指向 cow_ear_tag_detection） |
| 新 SHA256 | f1155ed1...a77746593af9f455f |

### 转换规则

- **去掉**前缀 `/data1/cow_multiview_new/cow_cross_time_reid/` → 改为项目根相对路径
- **保留**前缀 `/data1/cow_multiview_new/cow_ear_tag_detection/`（跨项目依赖）
- 不触碰其他列（数字、日期、sha256 等保持不变）

### 示例

转换前（行 2 列 24）：
```
/data1/cow_multiview_new/cow_cross_time_reid/data/gallery/images/2025-09-25-9_0770/.../cow_crop.jpg
```
转换后：
```
data/gallery/images/2025-09-25-9_0770/.../cow_crop.jpg
```

### 恢复方式

```bash
cp data/gallery/gallery_manifest.csv.bak_p3_20261214_162522 data/gallery/gallery_manifest.csv
```

---

## P3-3 · registry.yaml path_base 对齐 ✅

### 问题

P2 新增 7 条 external/ 路径的模型，但 path_base 仍声明 `"models/"` — 语义偏差。

### 修复

```yaml
# 前
path_base: models/  # 注：external/ 下的权重也在此注册，路径均相对项目根
# 后
path_base: ""  # 所有 path 字段均相对项目根（models/ 和 external/ 统一）
```

### 测试

`test_registry.py::test_paths_relative_and_exist` — 通过（所有 path 字段都是项目根相对路径）

---

## P3-4 · pre-existing 测试失败修复 ✅

### 根因

`reports/identity_gallery_quality_report.md:314` Markdown 表格引用 `[_ear_gallery_stats.json](_ear_gallery_stats.json)`，但 Phase 1 审计过程中该 JSON 侧车文件从未生成（审计脚本输出了 CSV 而非 JSON）。

### 修复

创建占位文件 `reports/_ear_gallery_stats.json`，最小化 JSON 说明 + 指向正式 CSV 产物。

### 测试

`test_docs_links.py::test_relative_links_resolve` — **通过**（P2 一直是 failed，现在绿了）

---

## P3-5 · GitHub 开源准备 ✅

### 新建文件

| 文件 | 内容 | 状态 |
|---|---|---|
| `LICENSE` | BSD-3-Clause（科研代码最常用） | ✅ |
| `pyproject.toml` | PEP 621 最小可用格式：项目名/版本/依赖/可选 extra（detect, ocr, reid, dev, all）+ pytest 配置 | ✅ pytest 自动识别 configfile |

### pytest 集成

pyproject.toml 的 `[tool.pytest.ini_options]` 已被 pytest 自动识别（`configfile: pyproject.toml`），无需单独 pytest.ini。

---

## 测试全绿验证

```
============================== 36 passed in 0.58s ==============================

tests/test_config.py         20 passed  (P2 config 统一后全绿)
tests/test_docs_links.py      4 passed  (P3 _ear_gallery_stats.json 修复)
tests/test_no_abs_paths.py    3 passed  (P3 LEGACY_ALLOWLIST 同步)
tests/test_registry.py        7 passed  (P3 path_base 对齐)
tests/test_reid_v2_preprocessing.py  2 passed  (P2 新 import 路径)
```

### 基线对比

| 阶段 | passed | failed |
|---|---|---|
| Phase 1 审计后 | 36 | 0 |
| Phase 2 后 | 35 | 1 (pre-existing) |
| **Phase 3 后** | **36** | **0** |

---

## Git 变更摘要

```
=== 本阶段变更 ===
M  tests/test_no_abs_paths.py        — LEGACY_ALLOWLIST 删 2 条
M  models/registry.yaml              — path_base: models/ → ""
M  data/gallery/gallery_manifest.csv — 1159 单元格绝对→相对
A  LICENSE                           — 新建
A  pyproject.toml                    — 新建
A  reports/_ear_gallery_stats.json    — 新建占位
A  archive/scripts_phase3_dc/        — 归档 4 个脚本
D  scripts/_execute_cleanup.py
D  scripts/_generate_cleanup_manifest.py
D  scripts/build_identity_data_index.py
D  scripts/review_weak_ids.py
A  data/gallery/gallery_manifest.csv.bak_p3_... — 备份文件
```

---

## 完整 Phase 2 + 3 汇总

### 工程结构

```
cow_cross_time_reid/
├── configs/
│   ├── project.yaml        ← 唯一主配置（+external 跨项目块）
│   ├── paths.yaml          ← P2 新建，路径参考
│   ├── datasets/cows_2026.yaml
│   └── models/{cow_det,eartag_det}.yaml
├── src/cow_reid/           ← 唯一正式 Python 包
│   ├── config.py
│   ├── datasets/{audit,selection}.py
│   ├── features/preprocessing.py   ← P2 从 ctreid 迁入
│   ├── identity/ear_tag_registry.py ← P2 从 ctreid 迁入 + P2-5 env 解析链
│   └── io/manifest.py
├── scripts/                ← 20 个活跃脚本
│   ├── build_926_confirmed_gallery.py    ← A 类主线
│   ├── build_reid_v2_dataset.py          ← A 类主线
│   ├── evaluate_925_expanded_independent.py ← A 类主线
│   ├── evaluate_926_cross_date.py        ← A 类主线
│   └── 16 个 B 类支撑脚本
├── models/registry.yaml    ← 10 条完整登记
├── LICENSE                 ← P3 新建
└── pyproject.toml          ← P3 新建
```

### 已执行的 Phase

| Phase | 主要动作 | 结果 |
|---|---|---|
| Phase 1 审计 | 8 份报告，只读 | — |
| Phase 2 结构收敛 | 删 9 空壳，迁 ctreid→cow_reid，配置统一，registry 补全，去硬编码 | 35 passed, 1 pre-existing fail |
| Phase 3 收尾 | 归档 D/C 脚本，manifest 路径相对化，path_base 对齐，docs_links 修复，LICENSE+pyproject.toml | **36 passed, 0 failed** |

---

## 研究主线对照

| 科研模块 | 当前工程支持 | 差距 |
|---|---|---|
| **P1 身份登记** | ✅ `cow_reid.identity.ear_tag_registry` + scripts/build_926_ear_tag_registration.py | 无正式 OCR 集成模块 |
| **P2 实例分割 + 跟踪** | ⚠️ registry 登记了 yolov8s-seg，scripts 有分割审核 | 无统一 `cow_reid.segmentation/` 子模块 |
| **P3 身份关联** | ✅ `cow_reid.features.preprocessing` + gallery_manifest | 无独立 `cow_reid.retrieval/` 关联模块 |
| **P4 身份图库** | ✅ data/gallery/ 202M + gallery_manifest | 路径已相对化，SHA256 完整 |
| **P5 ReID 特征学习** | ✅ data/features/ 320 NPZ + ReID V2 冻结数据集 | train_reid_baseline.py 是独立脚本，未统一进包 |
| **P6 跨日期评估** | ✅ evaluate_925/926 脚本 | 无统一 `cow_reid.evaluation/` 模块 |

**Phase 2+3 完成的是工程收敛**（单一包、统一配置、解耦硬编码、完整注册表）。
**Phase 4+ 需要进入科研实现**（正式开发 detection/segmentation/tracking/identity_association/retrieval 子模块）。

---

## 最终状态

- ✅ pytest **36/36 全绿**
- ✅ 唯一正式 Python 包：`src/cow_reid/`
- ✅ 配置规范化：project.yaml + paths.yaml + datasets.yaml + models.yaml
- ✅ 10 个模型完整登记（models/ + external/）
- ✅ scripts + src 零硬编码跨项目绝对路径（env var 可配置）
- ✅ gallery_manifest.csv 项目内路径相对化
- ✅ 开源准备：LICENSE + pyproject.toml
- ✅ 数据资产零损失（320 NPZ 特征、gallery mask、identity registry、reid_v2）
- ✅ Git 历史未重写，未自动 push

**暂停，等待人工验收。**
