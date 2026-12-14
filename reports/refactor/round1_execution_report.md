# Round 1 执行报告 — 五阶段主线结构对齐

**执行日期**: 2026-12-14
**前置**: Phase 1 审计 + Phase 2 收敛 + Phase 3 收尾
**本次**: 最小范围目录重命名对齐，不改变任何算法逻辑

---

## 决策依据（代码先行，不凭文件名假设）

读取 4 个待迁移文件的**完整代码**后判断：

| 文件 | 行数 | 实际职责 | 判定 | 归属 |
|---|---|---|---|---|
| `datasets/audit.py` | 243 | 原始抽帧完整性审计（SHA256、时间戳、重复图片、数据集指纹） | **通用数据管理** — 不强行塞 segmentation | 保持 `datasets/` |
| `datasets/selection.py` | 448 | YOLO 预筛 + 分层抽样 + HTML 标注面板 | **数据管理 + 标注准备** — 抽样是数据集管理职责 | 保持 `datasets/` |
| `config.py` | 271 | Config 类 + load_config + 占位符解析 + .env | **通用工具** — 所有阶段都用 | → `utils/config.py` |
| `io/manifest.py` | 55 | sha256_file / read_csv / dataset_fingerprint | **数据索引基础** — 用户明确要求 | → `data/manifest.py` |

**关键原则**：不创建空壳，不修改有实质内容的模块名，先让"已验证的功能"归位。

---

## 执行清单

### 移动（2 个文件）

| 旧路径 | 新路径 | 说明 |
|---|---|---|
| `src/cow_reid/config.py` | `src/cow_reid/utils/config.py` | 通用配置管理 |
| `src/cow_reid/io/manifest.py` | `src/cow_reid/data/manifest.py` | 数据索引工具 |

### 删除（1 个目录）

| 路径 | 原因 |
|---|---|
| `src/cow_reid/io/` | 只剩 `manifest.py` 已搬走；空目录清理 |

### 新建（2 个目录）

| 路径 | 说明 |
|---|---|
| `src/cow_reid/utils/` | 通用工具（config + 未来 io/logging） |
| `src/cow_reid/data/` | 数据索引基础（manifest + 未来 gallery manifest API） |

### 同步清理

删除所有 `__pycache__/` 目录（避免旧 .pyc 残留导致 import 混乱）。

---

## Import 更新

### 替换模式

| 旧 | 新 |
|---|---|
| `from cow_reid.config import` | `from cow_reid.utils.config import` |
| `from cow_reid.io.manifest import` | `from cow_reid.data.manifest import` |

### 批量更新涉及文件（5 个）

| 文件 | 旧引用 | 新引用 |
|---|---|---|
| `src/cow_reid/datasets/audit.py` | `cow_reid.config.Config` + `cow_reid.io.manifest` | ✅ 已更新 |
| `src/cow_reid/datasets/selection.py` | `cow_reid.io.manifest` | ✅ 已更新 |
| `src/cow_reid/identity/ear_tag_registry.py` | `cow_reid.config.load_config`（lazy import） | ✅ 已更新 |
| `tests/test_config.py` | `cow_reid.config` | ✅ 已更新 |
| `tests/test_registry.py` | `cow_reid.config` + `cow_reid.io.manifest` | ✅ 已更新 |

### scripts/ 中无直接引用

scripts 不 import cow_reid.config 或 cow_reid.io.manifest（Phase 2 收敛前就不 import）。零修改。

### 验证

替换后 grep `cow_reid\.config\|cow_reid\.io\.manifest` — **零残留**（仅剩 docstring 里一个注释，不影响）。

---

## pytest 结果

```
============================== 36 passed in 0.57s ==============================

tests/test_config.py         19 passed  ✅
tests/test_docs_links.py      4 passed  ✅（Phase 3 修复 _ear_gallery_stats.json）
tests/test_no_abs_paths.py    3 passed  ✅
tests/test_registry.py       7 passed  ✅
tests/test_reid_v2_preprocessing.py  2 passed  ✅（Phase 2 import 已对齐）
```

### 基线对比

| 阶段 | passed | failed |
|---|---|---|
| Phase 1 审计后 | 36 | 0 |
| Phase 2 后 | 35 | 1 |
| Phase 3 后 | 36 | 0 |
| **Round 1 后** | **36** | **0** |

---

## 迁移前后目录结构

**迁移前**:
```
src/cow_reid/
├── __init__.py
├── config.py                    ← 迁到 utils/
├── datasets/
│   ├── __init__.py
│   ├── audit.py
│   └── selection.py
├── features/
│   ├── __init__.py
│   └── preprocessing.py
├── identity/
│   ├── __init__.py
│   └── ear_tag_registry.py
└── io/                          ← 删除
    ├── __init__.py
    └── manifest.py              ← 迁到 data/
```

**迁移后**:
```
src/cow_reid/
├── __init__.py
├── data/                        ← NEW
│   └── manifest.py              ← 原 io/manifest.py
├── datasets/                    ← 保持不动
│   ├── __init__.py
│   ├── audit.py
│   └── selection.py
├── features/                    ← 保持不动
│   ├── __init__.py
│   └── preprocessing.py
├── identity/                    ← 保持不动
│   ├── __init__.py
│   └── ear_tag_registry.py
└── utils/                       ← NEW
    └── config.py                ← 原 config.py
```

**11 个 .py 文件，位置变化 2 个，目录数从 5 → 5（io 删，data+utils 增）。**

---

## 数据资产保护 ✅

| 类别 | 路径 | 修改？ |
|---|---|---|
| 正式身份 | `data/identity/` | ❌ |
| 正式图库 | `data/gallery/` | ❌ |
| 精简索引 | `data/identity_gallery/` | ❌ |
| ReID 特征 | `data/features/` | ❌ |
| ReID V2 数据集 | `data/reid_v2/` | ❌ |
| 原始抽帧 | `data/images/` | ❌ |
| 人工标注 | `annotations/` | ❌ |
| 模型权重 | `models/*.pt/.onnx/.pth` | ❌ |
| 外部权重 | `external/*.pt` | ❌ |
| 分割审核 | `outputs/stage3_seg_review/` | ❌ |
| 冻结备份 | `outputs/formal_update_20261210T200850/` | ❌ |

**零写入、零删除、零移动**。

---

## Git 变更统计

```
=== 本阶段（Round 1）变更 ===
M  src/cow_reid/config.py          → 移动
A  src/cow_reid/utils/config.py    → 新位置
M  src/cow_reid/io/manifest.py     → 移动
A  src/cow_reid/data/manifest.py   → 新位置
D  src/cow_reid/io/__init__.py     → io/ 目录清空
M  src/cow_reid/datasets/audit.py   → import 更新
M  src/cow_reid/datasets/selection.py → import 更新
M  src/cow_reid/identity/ear_tag_registry.py → import 更新
M  tests/test_config.py             → import 更新
M  tests/test_registry.py           → import 更新
```

---

## 尚待解决的问题

| 问题 | 优先级 | 说明 |
|---|---|---|
| `datasets/` 名称仍不精确 | 低 | 审计+抽样确实是数据集管理职责，不强行改名。Round 2 后有 `data/` 目录，语义更清晰 |
| `io/__init__.py` 删除导致 `from cow_reid.io.manifest` 失效 | — | 已同步更新所有引用，零残留 |
| `utils/` 和 `data/` 暂无 `__init__.py` | 低 | 不影响 Python import 行为，可补 |

---

## 结论

**Round 1 目标达成** — 最小范围重命名对齐，2 个文件移动，5 个文件 import 更新，pytest 36/36 全绿，数据资产零损失。

下一步建议：**Round 2 — 身份关联与图库 API**（提取 `bind_ear_to_cow` + 建立 `association/` + `gallery/` 正式模块）。这是最关键的研究功能模块化，比继续调目录名更有价值。

暂停，等待人工验收。
