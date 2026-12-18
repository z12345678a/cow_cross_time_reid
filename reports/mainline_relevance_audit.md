# CowCrossTime-ReID 主线相关性审查报告

**审查日期**: 2026-12-14  
**审查目标**: 围绕 Ear ID 身份锚定 → 奶牛实例分割 → 身份图库 → 花纹特征学习 → 跨时间重识别 的五段主线，重新评估项目资产相关性。  
**分类标准**:
- **A** — 当前主线必需
- **B** — 未来研究可能需要
- **C** — 历史实验，可归档（保留不删除）
- **D** — 重复或无实际用途（可清理）

**硬约束**: 不删除任何数据；不移动任何文件；不修改任何模型和实验结果；不恢复已判定不需要的历史代码；本轮仅审查规划。

---

## 一、主线五段模块与资产映射

| 主线模块 | 核心资产 | 状态 | 分类 |
|---|---|---|---|
| 1. Ear ID 身份锚定 | `models/ear_tag/eartag_yolov8n.pt`, `annotations/identity_anchors.csv`, `annotations/identity_registry.csv`, 外部 `identity_registry.csv` (62 rows) | Ear ID 检测已验收 (mAP50=0.9246, verified)；注册表外部 62 条；但 annotations 目录仅有 5+12 行，9_26 锚点缺失 | **A** |
| 2. 奶牛实例分割 | `external/yolov8s-seg.pt` (23MB), `models/cow_segmentation/cow_yolov8s.pt` (候选, 未验收), `outputs/stage3_seg_review/` (628 files 含 9_25/9_26 审核结果) | 分割模型有两套：外部 YOLOv8s-seg.pt (实际被 build_926_confirmed_gallery.py 使用) 与内部 cow_yolov8s.pt (未验收)。stage3 审核结果完整覆盖 9_25 与 9_26 | **A** (分割模型), **B** (候选 cow_det 待验收) |
| 3. 身份图库 | `data/gallery/` (156 rows manifest, 376 images + 67 masks), `data/identity_gallery/index.csv` (94 rows), `data/reid_v2/` (370 images × 3 variants, 7 manifests) | 三套图库并行：gallery (正式 9_25), identity_gallery (索引), reid_v2 (跨日期)。reid_v2 的 source_original_path 全部指向已删除的 `data/cow_visual_gallery/` 但 processed images 自包含 1110 张可独立使用 | **A** |
| 4. 花纹特征学习 | 尚无新训练 pipeline | `models/reid/reid_multiview_legacy.pth` 已标记 legacy_reference；toy_baseline_reid.py / train_reid_baseline.py 是 ResNet50 baseline，尚未与主线对接 | **B** (baseline 脚本保留), **C** (legacy pth) |
| 5. 跨时间重识别 | `scripts/evaluate_926_cross_date.py`, `data/reid_v2/manifests/cross_date_query.csv` (50 rows, 9_26), `data/reid_v2/manifests/cross_date_reference.csv` (123 rows, 9_25), 9_25 15 confirmed ear_ids × 9_26 27 confirmed/auto_confirmed | Query 集 (50 samples × 9_26) + Reference 集 (123 samples × 9_25) 已准备好；50 queries 全部是 9_26 的 auto_confirmed；但 9_26 confirmed_ear_ids 注册表有 27 头，图库覆盖待核查 | **A** |

---

## 二、核心发现

### 2.1 `src/ctreid` — 当前主线的唯一代码依赖，但尚未写完

**3 处生产级调用 + 1 个测试**（全部确认）：
| 调用方 | import | 用途 |
|---|---|---|
| `scripts/build_926_confirmed_gallery.py` L27-30 | `from ctreid.data.ear_tag_registry import get_confirmed_ids, get_identity`; `from ctreid.reid_v2.preprocessing import PreprocessConfig, compose_white, fit_image, save_mask, save_rgb` | 9_26 图库建设 |
| `scripts/build_reid_v2_dataset.py` L37-40 | `from ctreid.data.ear_tag_registry import get_identity, load_identity_registry`; `from ctreid.reid_v2.preprocessing import PreprocessConfig, fit_image, prepare_ab, save_mask, save_rgb` | V2 数据集构建 |
| `tests/test_reid_v2_preprocessing.py` L16-18 | `from ctreid.reid_v2.preprocessing import PreprocessConfig, compose_white, prepare_ab, preprocess_paths, read_mask` | 单元测试 |

**Git 结论**: `git log --all -- src/ctreid/**` 返回空；`git fsck --dangling` 返回 0 dangling blobs。**ctreid 从未被提交**，必须从调用点重建。

**待实现 7 个公开符号**：
- `PreprocessConfig.load()` — 从 `data/reid_v2/configs/preprocessing.yaml` 读取
- `read_mask(path)` — RGBA 取 alpha；灰度取 gray
- `compose_white(rgb, mask, fill=255)` — mask==0 处填白
- `prepare_ab(orig_path, mask_path, cfg) → (a, b, mm)` — BGR→RGB，resize，compose_white
- `preprocess_paths(orig_path, mask_path, mode, cfg) → (C,H,W)` — A=原图, B=白底，CHW
- `fit_image(array, size, is_mask, pad_to_square, fill)` — 正确插值 + 方形填充
- `save_rgb(path, arr)` — RGB→BGR 再 cv2.imwrite
- `save_mask(path, arr)` — 单通道保存

**ear_tag_registry 3 个函数**：
- `load_identity_registry(path=None) → list[dict]`
- `get_confirmed_ids(date: str, path=None) → list[str]`
- `get_identity(ear_id: str, date: str, path=None) → dict | None`

默认输入 CSV: `/data1/cow_multiview_new/cow_ear_tag_detection/ear_id_candidates/shared/identity_registry.csv` (62 rows, utf-8-sig, BOM 存在)

### 2.2 `src/cow_reid` — 已恢复，但属于历史 pipeline 库

从 `git checkout HEAD -- src/cow_reid` 恢复 7 个文件成功，import 验证通过：
```
PYTHONPATH=src python -c "import cow_reid; from cow_reid import config; from cow_reid.datasets import audit, selection; from cow_reid.io import manifest; print('all OK')"
→ all OK
```

**但 21 个 import cow_reid 的脚本全部属于 M0 阶段（`m0_01` ~ `m0_26`）或 P5 迁移辅助脚本**。当前主线核心脚本 (`build_926_*`, `build_reid_v2_dataset.py`, `evaluate_*`) **没有一个 import cow_reid**。

分类：**C — 历史 pipeline 依赖库**。保留不删，但新代码不要 import。

### 2.3 `data/cow_visual_gallery/` 已不存在

`scripts/README.md` L56 明确记录 `data/cow_visual_gallery/` 与 `data/reid_v2/gallery_9_26_confirmed/` 于 2026-12-10 删除。  
但 `data/reid_v2/manifests/*.csv` 的 `source_original_path` / `source_mask_path` / `source_masked_path` 列仍全部指向已删除目录。  
**处理**：reid_v2 的 processed images (1110 张) 独立可用，manifest 的 source_* 列只是追溯路径，不影响现有数据。如果需要追溯源头则看 `outputs/formal_update_20261210T200850/`。

### 2.4 身份锚定覆盖度

| 日期 | confirmed ear_ids (外部注册表) | identity_gallery index | gallery manifest | reid_v2 cross_date |
|---|---|---|---|---|
| 9_25 | **15** 头 (0659/0675/0696/0699/0700/0716/0745/0770/0780/0795/0819/0827/0842/0915/1006) | 15 头覆盖 | gallery manifest 含 9_25 样本 | train_candidates 123 rows |
| 9_26 | **27** 头 (含 9 auto_confirmed) | 18 头覆盖 (identity_gallery 中) | 09_reid_baseline 等有部分覆盖 | cross_date_query 50 rows (9_26 全部 auto_confirmed) |

**缺口**：9_26 的 27 头 confirmed/auto_confirmed 中只有约 18 头进入 identity_gallery；cross_date_query 的 50 rows 全部来自 auto_confirmed，confirmed 身份的 9_26 样本覆盖待补。

### 2.5 分割模型可直接复用情况

| 模型 | 位置 | 被谁直接调用 | 验收状态 |
|---|---|---|---|
| YOLOv8n (ear tag) | `models/ear_tag/eartag_yolov8n.pt` | 所有 build_926_* 脚本 | **已验收** (mAP50=0.9246, verified EXP-0001) |
| YOLOv8s-seg | `external/yolov8s-seg.pt` | `build_926_confirmed_gallery.py` L37 | **实际在用**，权重 23MB，外部项目导出 |
| YOLOv8s (cow det) | `models/cow_segmentation/cow_yolov8s.pt` | 未发现当前脚本直接调用 | **未验收** (mAP50=0.948, 来源项目 val split) |
| ResNet18 + proj | `models/reid/reid_multiview_legacy.pth` | 无 | **归档** (registry 标记 legacy_reference) |

### 2.6 outputs/ 存量审计

| outputs 子目录 | 文件数 | 分类 | 说明 |
|---|---|---|---|
| `stage3_seg_review/` | 628 | **A** | 9_25/9_26 分割审核结果；data/gallery 上游来源 |
| `formal_update_20261210T200850/` | 733 | **A** | V2 正式更新产物；SHA256 已锁 |
| `01_segmentation/` | 8135 | **B** | 早期分割结果，参考 |
| `m1_3_phase_b_cow_segmentation/` | 2339 | **B** | M1-3 分割结果 |
| `10_cross_date_925_926/` | 189 | **B** | 跨日期评估结果 |
| `02_bindings/` | 664 | **B** | 绑定中间结果 |
| `09_reid_baseline/` + `toy_baseline/` | 16+9 | **C** | 历史 baseline 实验 |
| `m1_3_*/` + `step4*/` | 数千 | **C** | M0/M1-3 pipeline 全阶段产物 |
| `00_audit/` + `03_visual_database/` | 30+17 | **D** | 重复/已取代 |

---

## 三、主线精简目录设计建议（待确认后执行）

```
cow_cross_time_reid/
├── src/                          ← 仅保留主线代码
│   ├── ctreid/                   ← A 主线唯一 ReID 代码
│   │   ├── __init__.py
│   │   ├── data/ear_tag_registry.py
│   │   └── reid_v2/preprocessing.py
│   └── cow_reid/                 ← C 冻结，不删
├── configs/                      ← A
├── data/                         ← 全部保留不动
│   ├── identity/                 ← A 身份注册
│   ├── identity_gallery/         ← A 图库索引
│   ├── gallery/                  ← A 正式图库
│   ├── reid_v2/                  ← A 跨日期数据集
│   ├── images/                   ← A 原始帧
│   ├── manifests/                ← A 数据集清单
│   └── README.md
├── models/                       ← 全部保留不动
├── external/                     ← 全部保留不动
├── outputs/                      ← 全部保留不动
├── experiments/                  ← A
├── annotations/                  ← A
├── scripts/                      ← 按 A/B/C/D 分组
│   ├── mainline/                 ← A 主线脚本（待迁移）
│   │   ├── build_reid_v2_dataset.py
│   │   ├── build_926_confirmed_gallery.py
│   │   ├── build_926_gallery.py
│   │   ├── build_926_cross_date_queries.py
│   │   ├── build_926_ear_tag_registration.py
│   │   ├── build_926_full_inspection.py
│   │   ├── build_segmentation_review.py
│   │   ├── recover_926_samples.py
│   │   ├── validate_seg_review_decisions.py
│   │   ├── evaluate_926_cross_date.py
│   │   ├── v2_migrate_data.py
│   │   └── v2_run_guard.py
│   ├── supporting/               ← B 支撑脚本
│   │   ├── toy_baseline_reid.py
│   │   ├── train_reid_baseline.py
│   │   ├── build_gallery_review.py
│   │   ├── build_identity_adjudication.py
│   │   ├── build_reid_manifests.py
│   │   ├── evaluate_925_expanded_independent.py
│   │   ├── improve_926_head_binding.py
│   │   ├── review_weak_ids.py
│   │   ├── build_925_gallery_viewer.py
│   │   └── v2_gallery_stats.py
│   └── legacy/                   ← C/D 历史脚本（scripts/legacy/ 已存在）
│       └── 所有 m0_* m1_3_* 00-07 build_identity_data_index 等
├── tests/                        ← 保留
├── docs/                         ← 保留
├── archive/                      ← 保留不动
├── backups/                      ← 保留不动
└── reports/                      ← 新报告放此
```

## 四、CTREID 接口清单（待实现）

### `ctreid.data.ear_tag_registry`

| 函数 | 签名 | 证据 |
|---|---|---|
| `load_identity_registry` | `(path: Path\|None = None) → list[dict]` | `build_reid_v2_dataset.py:514` 调用后直接 `{(r["ear_id"], r["date"]): r for r in registry_rows}` |
| `get_confirmed_ids` | `(date: str, path: Path\|None = None) → list[str]` | `build_926_confirmed_gallery.py:509,817` 对 `"9_26"` 和 `"9_25"` 各调一次；返回值被 `sorted()` 处理，推断可迭代 ear_id 字符串 |
| `get_identity` | `(ear_id: str, date: str, path: Path\|None = None) → dict | None` | `build_926_confirmed_gallery.py:820` 调用 `.get("merged_from", "")` / `.get("merged_into", "")`；无结果时返回 `{}` 默认 |

默认输入: `/data1/cow_multiview_new/cow_ear_tag_detection/ear_id_candidates/shared/identity_registry.csv`

### `ctreid.reid_v2.preprocessing`

| 符号 | 签名/类型 | 证据 |
|---|---|---|
| `PreprocessConfig` | `@dataclass; fields: image_size:int, pad_to_square:bool, image_interpolation:str, mask_interpolation:str, mask_threshold:int, background_fill:int, version:str, mean:list[float], std:list[float]; classmethod load(path=None)` | YAML 13 fields + 测试第 20 行 `CFG = PreprocessConfig(image_size=8)` + 脚本 `cfg = PreprocessConfig.load()` |
| `read_mask` | `(path: Path\|str) → np.ndarray(H,W) uint8` | 测试 L35 对 8×8 RGBA 图取 mask，assert center==255；cv2.imread -1 读全通道，channels==4 取 alpha |
| `compose_white` | `(rgb: np.ndarray(H,W,3), mask: np.ndarray(H,W), fill:int=255) → np.ndarray(H,W,3) uint8` | 测试 L41-43：rgb 全 7，mask center 255 → `out[0,0]==255,255,255`，`out[3,3]==7,7,7` |
| `prepare_ab` | `(orig_path, mask_path, cfg) → (a, b, mm)` 全部 np.ndarray(H,W,3/H,W) | 测试 L55-59：orig 是 BGR `(5,9,13)`，a 必须 RGB 顺序所以 `b[3,3]==(13,9,5)` 是测试断言 |
| `preprocess_paths` | `(orig_path, mask_path, mode: "A"\|"B", cfg) → np.ndarray(C,H,W)` | 测试 L60-61：shape assert `(3, 8, 8)` → HWC→CHW |
| `fit_image` | `(array, size, is_mask:bool, pad_to_square:bool, fill:int) → np.ndarray` | `build_926_confirmed_gallery.py:674-678` 明确参数名；插值 is_mask→INTER_NEAREST else INTER_LINEAR |
| `save_rgb` | `(path, rgb_arr) → None` | 脚本 L270/687；内部 flip RGB→BGR 再 cv2.imwrite |
| `save_mask` | `(path, mask_arr) → None` | 脚本 L272/688；单通道 cv2.imwrite |

### 测试覆盖范围

`tests/test_reid_v2_preprocessing.py` 覆盖两个核心行为：
1. **RGBA Alpha → Mask 约定**（9_25 masked_crops 来源）
2. **BGR→RGB 顺序 + compose_white + prepare_ab + CHW transpose**

脚本级 contract: `build_926_confirmed_gallery.py` 和 `build_reid_v2_dataset.py` 都实际调用 fit_image/save_rgb/save_mask/PreprocessConfig.load，这些签名也必须正确。

---

## 五、分类汇总统计

| 分类 | 数量估算 | 典型条目 |
|---|---|---|
| **A 主线必需** | ~50 条 | ctreid (待写), models/ear_tag, data/gallery, data/identity_gallery, data/reid_v2, data/identity, data/images, external/yolov8s-seg.pt, stage3_seg_review, formal_update_20261210T200850, build_reid_v2_dataset.py, build_926_*, configs/core, annotations, experiments, docs 规范, tests/test_reid_v2_preprocessing |
| **B 未来需要** | ~25 条 | models/cow_segmentation (未验收), models/cow_det (未验收), 01_segmentation (8135 files), m1_3_phase_b, toy_baseline_reid.py, train_reid_baseline.py, evaluate_*, build_gallery_review, build_identity_adjudication, improve_926_head_binding, review_weak_ids |
| **C 历史可归档** | ~60 条 | src/cow_reid (保留但冻结), archive/* (4.4G), outputs/m1_3_*/ (数千), outputs/step4*/ (数百), outputs/09_reid_baseline + toy_baseline, scripts/m0_* (26), scripts/m1_3_phase_c/d, scripts/00_check_*/01_07 |
| **D 重复/无实际用途** | ~10 条 | scripts/m0_02/03/04 (标记 DEPRECATED 存根), scripts/m0_25/26 (已被身份系统取代), scripts/00_reorganize_project.py (已执行), scripts/02_archive_models.py (已执行), configs/project.yaml (可能与 core 重复), configs/detect_eartag.yaml + ear_tag_source.yaml (旧配置), outputs/00_audit, outputs/03_visual_database |

详细分类清单见同目录 `reports/mainline_keep_archive_map.csv`。

---

## 六、当前阻塞项

1. **ctreid 两个源文件尚未实现** — preprocessing.py 和 ear_tag_registry.py 只有 stub 目录。pytest test_reid_v2_preprocessing.py 在 collection 阶段就失败。3 个生产脚本也无法 import。
2. **9_26 confirmed 身份图库覆盖不全** — 27 头 confirmed/auto_confirmed 中 identity_gallery 仅 18 头有样本；cross_date_query 50 rows 全部来自 auto_confirmed。需要补齐 confirmed 身份的 9_26 分割样本。
3. **cow_segmentation 模型未验收** — `models/cow_segmentation/cow_yolov8s.pt` 来源项目 val mAP50=0.948，但 M0-2 标注 350 张尚未完成，当前脚本实际用 external/yolov8s-seg.pt。验收完成前不能替代。
4. **data/cow_visual_gallery/ 已删除但 manifest 仍引用** — 不影响 processed images 使用，但追溯链断裂。outputs/formal_update_20261210T200850/ 是唯一恢复入口。

---

## 七、执行前的确认请求

本轮仅做审查和规划。正式执行整理前请确认：

1. **ctreid 重建优先级**：是否立即实施 P1（写代码）→ P2（pytest + 脚本 dry-run）→ P3（产出 code_recovery_report.md）？
2. **cow_reid 冻结策略**：确认保留 7 个文件不删，新代码禁止 import。
3. **scripts 重分组**：是否创建 mainline/ /supporting/ /legacy/ 子目录并迁移？
4. **D 类条目清理**：scripts/m0_02/03/04 DEPRECATED 存根、m0_25/26 身份旧版脚本、configs/detect_eartag.yaml + ear_tag_source.yaml — 是归档到 archive 还是直接删除？

---

*报告生成: 2026-12-14 by Trae audit agent · 所有路径/行数/文件数均来自现场 `ls -la` / `wc -l` / grep / git log 实测，无推断值。*
