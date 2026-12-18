# Round 2 分析报告 — 身份关联 API 提取

**只读分析** — 不修改任何文件。
**脚本**: `scripts/phase_c_association/build_926_confirmed_gallery.py`（993 行）

---

## A. `bind_ear_to_cow` 完整执行流程

函数签名（行 167）：
```python
def bind_ear_to_cow(ear_bbox, dets, seg_inst, frame_shape) -> dict:
```

### 执行路径

```
1. 计算耳标中心 ec = ((x1+x2)/2, (y1+y2)/2)

2. if seg_inst 存在（YOLOv8s-seg 可用）：
   ├── 2a. 遍历所有分割实例，筛选：
   │     mask_distance(seg.dt, ec) ≤ MAX_MASK_DIST (45px)
   │     计算 ear_bbox 被 seg_mask 覆盖的比例 overlap
   │     → 得到候选列表 cands
   │
   ├── 2b. cands 为空（耳标没被任何 mask 覆盖）：
   │     ├── center_inside 唯一牛体 bbox → bbox_contain_fallback
   │     ├── 多个牛体 bbox 包含 → ambiguous("bbox_contains_multiple_cows")
   │     └── 无牛体包含 → unbound("ear_far_from_all_cows")
   │
   ├── 2c. cands 有 overlap ≥ 0.5 的实例（强证据）：
   │     ├── 恰好 1 个 → seg_mask 强绑定
   │     └── > 1 个 → ambiguous("ear_inside_multiple_cow_masks")
   │
   └── 2d. cands 全部 overlap < 0.5（弱证据）：
         └── 距离阈值判定（1 个候选 或 距离比大）→ seg_mask 弱绑定
             否则 ambiguous("ear_near_multiple_cows")

3. else（无 seg_inst，降级）：
   └── center_inside 唯一牛体 bbox → bbox_contain_fallback
       无/多个 → unbound 或 ambiguous

4. 映射到 CowTracker 的 track_id：
   ├── dets 为空 → unbound("no_cow_detection")
   ├── IoU(匹配到的 bbox, det.bbox) 排序
   ├── best_iou < 0.30 → unbound("seg_cow_no_track")
   ├── second_iou ≥ best × 0.9 且 ≥ 0.30 → ambiguous("seg_cow_track_ambiguous")
   └── 唯一 → status="unique", 绑定 track_id

5. 返回 dict（status="unique"）：
   {status, binding_method, cow_track_id, cow_bbox, cow_conf,
    seg_bbox, seg_conf, mask, match_iou, ear_center_to_mask}

6. 或失败：
   {status="ambiguous", reason="..."}
   {status="unbound", reason="..."}
```

### 失败状态汇总（9 种 reason）

| reason | 触发条件 |
|---|---|
| `bbox_contains_multiple_cows` | 耳标中心被 ≥2 个牛体 bbox 包含，seg 不可用 |
| `ear_far_from_all_cows` | 耳标中心不在任何牛体 bbox 内，seg 不可用 |
| `ear_inside_multiple_cow_masks` | ≥2 个 seg mask 覆盖耳标（overlap≥0.5） |
| `ear_near_multiple_cows(d0,d1)` | 多 seg mask 候选，距离无法唯一区分 |
| `no_seg_and_no_unique_bbox` | seg 不可用且 bbox 也不唯一 |
| `no_cow_detection` | 该帧无牛体检测 |
| `seg_cow_no_track` | seg 匹配到的实例无法映射到 dets 中的 track（IoU<0.30） |
| `seg_cow_track_ambiguous` | 第二候选 IoU 接近第一（≥0.9×best） |

---

## B. 输入参数

| 参数 | 类型 | 形状 | 来源 | 含义 |
|---|---|---|---|---|
| `ear_bbox` | `list[float]` | [x1, y1, x2, y2] | 耳标项目候选池 → JSON → 脚本读入 | 耳标检测框（像素坐标） |
| `dets` | `list[dict]` | 每个 dict 见下 | `detect_cows(cow_model, frame)` → `CowTracker.update()` | 该帧的牛体检测（含 track_id） |
| `seg_inst` | `list[dict]` | 每个 dict 见下 | `segment_cows(seg_model, frame)` | 该帧的奶牛分割实例 |
| `frame_shape` | `tuple[int,int,int]` | (h, w, 3) | `FrameReader.read(fi).shape` | 视频帧形状 |

**dets dict 字段**（`CowTracker.update()` 后）：
```python
{"bbox": [x1,y1,x2,y2], "conf": float, "track_id": int}
```

**seg_inst dict 字段**（`segment_cows()` 后）：
```python
{
    "bbox": [x1,y1,x2,y2],   # numpy → list
    "mask": np.ndarray,      # bool, shape=(h,w)
    "dt":   np.ndarray,      # float32, distance transform (~mm 单位转像素距离)
    "conf": float,
}
```

### 外部常量（脚本第 50-51 行）

| 常量 | 值 | 位置 | 含义 |
|---|---|---|---|
| `MAX_MASK_DIST` | 45 | bind_ear_to_cow 内 | mask distance transform 阈值（耳标中心到最近 mask 边界的像素距离） |
| IoU 匹配阈值 | 0.30 | bind_ear_to_cow L225 | seg→track 最小 IoU |
| ambiguous 第二候选比 | 0.9 | bind_ear_to_cow L227 | second_iou ≥ best × 0.9 视为歧义 |

这三个是绑定策略的核心超参，应该在提取后的模块里参数化。

---

## C. 输出结果及其使用

### unique 状态返回

```python
{
    "status":         "unique",
    "binding_method": "seg_mask" | "bbox_contain_fallback",
    "cow_track_id":   int,           # 从 CowTracker 来的临时 ID（非真实身份）
    "cow_bbox":       [x1,y1,x2,y2], # 匹配到的 CowTracker bbox
    "cow_conf":       float,
    "seg_bbox":       [x1,y1,x2,y2], # seg 实例的 bbox
    "seg_conf":       float,
    "mask":           np.ndarray | None,
    "match_iou":      float,         # seg_bbox vs cow_bbox
    "ear_center_to_mask": float | None,  # mask_distance 结果（像素）
}
```

脚本中的使用位置（L586-600）：
```python
res = bind_ear_to_cow(a["bbox"], dets, seg_inst, frame.shape)
if res["status"] == "unique":
    bindings[res["cow_track_id"]].append({...})   # 按 track_id 分组绑定证据
else:
    uncertain_rows.append(write_uncertain(...))    # 记录 ambiguous/unbound
```

### ambiguous / unbound 状态返回

```python
{"status": "ambiguous" | "unbound", "reason": "..."}
```

脚本直接写进 `uncertain_samples.csv`，并生成 HTML 审核面板。

---

## D. 关联规则详解

### 规则 1：耳标中心是唯一锚点

所有判断基于耳标 bbox 的中心点 `ec = ((x1+x2)/2, (y1+y2)/2)`。**不用 bbox 区域做判断**——因为耳标检测质量不稳定，中心点最可靠。

### 规则 2：优先用分割 mask（seg_mask 方法）

```python
for seg in seg_inst:
    d = mask_distance(seg.dt, ec)   # 耳标中心到 mask 边界的距离
    if d > MAX_MASK_DIST:            # 太远 → 排除
        continue
    overlap = ear_bbox_area_covered_by_seg_mask / ear_bbox_area
```

两个约束：
- **距离约束**：`mask_distance ≤ 45px`（排除远处牛体）
- **覆盖约束**：`overlap ≥ 0.5` 视为强覆盖

### 规则 3：强覆盖 → 唯一绑定

```python
if len(strong_evidence) == 1:
    picked = strong[0]     # 直接选
elif len(strong_evidence) > 1:
    ambiguous              # 多个 seg mask 都覆盖耳标
```

### 规则 4：弱覆盖 → 距离比判定

```python
# 无强覆盖，但仍有候选（mask_distance 近）
if len(cands) == 1 or (d0 <= 10 and (d1 >= 2*d0 + 40 or d1 >= 200)):
    picked = cands[0]      # 近且与第二候选拉开足够距离
else:
    ambiguous              # 多 seg mask 距离接近
```

`d0` 和 `d1` 是最小两个 `mask_distance`。阈值：`d0≤10` 且 `d1≥2×d0+40` **或** `d1≥200`。

### 规则 5：seg 不可用 → 降级到 bbox_contain

```python
containing = [d for d in dets if center_inside(d["bbox"], ear_bbox)]
if len(containing) == 1:
    chosen = containing[0]   # 唯一 bbox 包含耳标中心
    binding_method = "bbox_contain_fallback"
else:
    ambiguous or unbound
```

**明确禁止**：直接用耳标 bbox 代替牛体区域做绑定。必须有独立牛体 bbox 包含耳标中心。

### 规则 6：最终映射到 CowTracker track_id（非直接用 seg 或 bbox）

```python
# 找到 seg/bbox 匹配后，还要确认能映射到当前帧的 CowTracker track
best_iou = max IoU(chosen_bbox, det.bbox)
second_iou = 第二候选

if best_iou < 0.30:
    unbound("seg_cow_no_track")      # seg/bbox 和 track 无法对齐
elif second_iou >= best_iou * 0.9 and second_iou >= 0.30:
    ambiguous("seg_cow_track_ambiguous")
else:
    unique → 绑定 track_id
```

这防止了：
- **把分割框直接冒充牛体**（seg 匹配不到 track 时宁可 unbound）
- **多牛体离得太近导致 track 歧义**

### 规则 7：允许 unbound / ambiguous，不强行绑定

9 种 reason 全部**返回状态不绑定**。脚本把这些写入 `uncertain_samples.csv`，生成人工审核面板。

---

## E. 当前函数的外部依赖

### 内部辅助函数（同文件）

| 函数 | 行 | 纯函数？ | 可提取？ |
|---|---|---|---|
| `iou(a, b)` | 91-96 | ✅ 纯 | ✅ 一并提取 |
| `center_inside(outer, inner)` | 99-101 | ✅ 纯 | ✅ 一并提取 |
| `mask_distance(dt, pt)` | 144-148 | ✅ 纯 | ✅ 一并提取 |

### 全局常量（脚本顶层）

| 常量 | 值 | 行 | 应该参数化 |
|---|---|---|---|
| `MAX_MASK_DIST` | 45 | 50 | ✅ `BindConfig.max_mask_dist` |
| IoU 匹配阈值 | 0.30 | L225 in function | ✅ `BindConfig.min_seg_track_iou` |
| ambiguous 第二候选比 | 0.9 | L227 | ✅ `BindConfig.ambiguous_ratio` |
| 弱覆盖 d0 阈值 | 10 | L203 | ✅ `BindConfig.weak_near_threshold` |
| 弱覆盖 d1 拉开 | `2*d0+40` 或 200 | L203 | ✅ `BindConfig.weak_gap_min` |
| 强覆盖 overlap | 0.5 | L193 | ✅ `BindConfig.strong_overlap_min` |

### 不应该提取的（脚本 pipeline 层）

| 函数 | 原因 |
|---|---|
| `CowTracker` | YOLO 跟踪 + 文件 IO |
| `detect_cows / segment_cows` | YOLO 模型调用 |
| `FrameReader` | 视频 IO |
| `load_anchors / recover_bbox_from_evidence` | 外部项目依赖 |
| `cluster_anchors / select_sample_frames` | 脚本级策略 |
| `quality_of / clean_mask` | 样本质量（非绑定） |
| `build_report / build_review_html` | UI 生成 |

---

## F. 哪些可以独立提取，哪些留在脚本

### 可以提取到 `cow_reid.association` 的

```
cow_reid/association/
├── __init__.py          # re-export public API
└── ear_cow_binding.py   # 核心模块
    ├── BindConfig        # dataclass：7 个阈值参数
    ├── iou()             # 纯函数
    ├── center_inside()   # 纯函数
    ├── mask_distance()   # 纯函数
    ├── bind_ear_to_cow() # 主算法（重签名 + BindConfig 参数）
    └── EarCowBindingResult # TypedDict / dataclass：unique/ambiguous/unbound 统一返回
```

### 留在脚本层的（pipeline orchestration）

- YOLO 模型加载与调用
- 视频 IO
- Anchor 加载（跨项目依赖）
- Track 聚类（cluster_anchors）
- 多帧样本筛选（select_sample_frames）
- 质量评估（quality_of）
- 文件写入与 manifest 生成
- HTML 审核面板
- 跨日期候选关联（脚本 L811-839）

---

## G. 建议的正式 API 签名

```python
from dataclasses import dataclass
from typing import TypedDict
import numpy as np

@dataclass
class BindConfig:
    """bind_ear_to_cow 的超参数阈值。"""
    max_mask_dist: float = 45.0          # 耳标中心到 mask 边界最大像素距离
    strong_overlap_min: float = 0.5      # 耳标 bbox 被 seg mask 覆盖比例 → 强证据
    min_seg_track_iou: float = 0.30      # seg 匹配 → CowTracker track 最小 IoU
    ambiguous_ratio: float = 0.9          # 第二候选 IoU ≥ best × ratio → 歧义
    weak_near_threshold: float = 10.0     # 弱覆盖时 d0 最大距离
    weak_gap_min: float = 200.0           # 弱覆盖时 d1 最小距离（或 2×d0+40）

@dataclass
class BindResult:
    """bind_ear_to_cow 的统一返回。"""
    status: Literal["unique", "ambiguous", "unbound"]
    reason: str | None = None
    binding_method: Literal["seg_mask", "bbox_contain_fallback", None] = None
    cow_track_id: int | None = None
    cow_bbox: list[float] | None = None
    cow_conf: float | None = None
    seg_bbox: list[float] | None = None
    seg_conf: float | None = None
    mask: np.ndarray | None = None
    match_iou: float | None = None
    ear_center_to_mask: float | None = None

def bind_ear_to_cow(
    ear_bbox: list[float],                    # [x1, y1, x2, y2] 像素坐标
    cow_detections: list[dict],               # [{bbox, conf, track_id}]
    seg_instances: list[dict],                # [{bbox, mask, dt, conf}] 或 []
    frame_shape: tuple[int, int, int],        # (h, w, c)
    config: BindConfig | None = None,
) -> BindResult:
    ...
```

### 单元测试方案

覆盖矩阵（最小集合）：

| 测试 | 输入 | 预期 |
|---|---|---|
| 1. 强 seg 唯一覆盖 | 1 seg mask 完全覆盖 ear_bbox（overlap≥0.5）+ 唯一 track | unique, binding_method=seg_mask |
| 2. 弱 seg 单候选 | 1 seg mask 近但 overlap<0.5，d0≤10，d1≥200 | unique, seg_mask |
| 3. 无 seg → 唯一 bbox | seg=[], dets 恰好 1 个 bbox 包含 ear center | unique, bbox_contain_fallback |
| 4. ambiguous：多 seg 强覆盖 | 2 seg mask 都 overlap≥0.5 | ambiguous, ear_inside_multiple |
| 5. ambiguous：seg→track 歧义 | 第二 det IoU ≥ 0.9×best 且 ≥ 0.30 | ambiguous, seg_cow_track_ambiguous |
| 6. unbound：dets 空 | seg 有，dets=[] | unbound, no_cow_detection |
| 7. unbound：seg→track IoU 低 | seg 匹配的 bbox 和所有 det IoU<0.30 | unbound, seg_cow_no_track |
| 8. unbound：ear 远 | seg_mask 不在 MAX_MASK_DIST 内 + 无 det 包含 ear center | unbound, ear_far_from_all_cows |
| 9. seg 空 → 多 bbox 包含 | seg=[], dets 有 2 个 bbox 包含 ear center | ambiguous, bbox_contains_multiple |
| 10. 边界：空输入 | ear_bbox 越界 / seg mask 尺寸不匹配 | 不崩，返回合理状态 |

所有测试用**合成数据**（构造 dict），不需要 YOLO 调用，不需要视频文件。

---

## H. 提取前后一致性验证方案

### 方案：脚本回归测试

1. 写一个一次性的对照脚本，用**同一批输入帧**，同时调用：
   - 原始 `bind_ear_to_cow`（import 自脚本）
   - 新 `cow_reid.association.bind_ear_to_cow`

2. 输入准备：
   - 从 `data/gallery/gallery_manifest.csv` 选 100 个 confirmed 样本
   - 用相同的 YOLO 模型跑一遍，得到 ear_bbox、dets、seg_inst
   - 或直接从现有 uncertain_samples.csv 构造 100 个输入对

3. 对比维度：
   - `status` 必须完全一致
   - `reason` 必须完全一致
   - `binding_method` 必须完全一致
   - `cow_track_id` 必须完全一致
   - `match_iou` 数值容差 < 1e-4（numpy float 精度）
   - `mask` 数组完全相等（np.array_equal）

4. 验证现有图库不变化：
   ```bash
   # 提取前运行 build_926_confirmed_gallery.py 输出 → 备份
   cp -r data/reid_v2/gallery_9_26_confirmed /tmp/gallery_before
   # 提取后运行同一脚本（改 import 到新 API）
   diff -r /tmp/gallery_before data/reid_v2/gallery_9_26_confirmed \
     --brief --exclude=*.log --exclude=*.csv  # CSV 里可能有时间戳字段
   ```

5. 核心 manifest 字段完全一致：
   - `manifests/cow_samples.csv` 的行数、quality_status 分布、track_scope 分布
   - `manifests/uncertain_samples.csv` 的 ambiguous/unbound 分布、reason 频率
   - `manifests/identity_summary.csv` 的 verified/provisional/rejected 计数

### 回滚方案

如果验证发现差异，脚本可以继续 import 旧的本地函数——**提取后脚本仍然保留完整 pipeline 代码**，只是核心算法变成了可 import 的模块。

---

## Round 2 最小实施方案

### Step 1：建立模块 + 纯函数（不影响脚本）

- 创建 `src/cow_reid/association/__init__.py`
- 创建 `src/cow_reid/association/ear_cow_binding.py`
- 提取 4 个纯函数 + BindConfig dataclass + BindResult dataclass
- bind_ear_to_cow 重签名，改用 BindConfig 参数化 7 个阈值

**这一步不修改任何脚本**。

### Step 2：回归验证

- 写一次性测试脚本（不在 tests/ 里）：对比新旧 API 的输出一致性
- 跑 100+ 样本对，确认 100% 匹配
- 如果差异 > 0 → 先修复模块，不急着改脚本

### Step 3：脚本切 import + 跑完整 pipeline

- 在 `build_926_confirmed_gallery.py` 中，把 `from ... import bind_ear_to_cow` 改为新模块
- 运行完整 pipeline（9_26），对比新旧 gallery manifest
- 完全一致 → 提交；有差异 → 回滚 import

### Step 4：正式 pytest + 清理

- 把 10 个单元测试加入 `tests/test_ear_cow_binding.py`
- pytest 全绿 → commit
- 脚本里的辅助函数（iou, center_inside, mask_distance）可以删除或保留为兼容 import

### 约束

- ✅ 不修改 data/ 下任何文件
- ✅ 不重新训练模型
- ✅ 不创建 apps/ 或新的 phase 目录
- ✅ 不清理旧脚本的其他逻辑
- ✅ 不尝试 Round 3（seg_mask 清理、quality_of 参数化等）
- ✅ 所有改动通过 pytest + 回归验证

---

## git log 核对

| commit | hash | 说明 |
|---|---|---|
| 1 | `4051a61` | P5 工程独立化收尾（pre-existing baseline） |
| 2 | `05cf8fe` | Phase 2+3+Round 1 主线收敛（64 files） |
| 3 | `8a2ef02` | 审计报告 + LICENSE + pyproject + D/C 归档 |
| 4 | `8856ff6` | scripts 按 5 phase git mv + allowlist 更新 |
| 5 | `6f93749` | README 重写 + phase4 映射报告 |
| 6 | `db01ac8` | README 补回标注规范链接 |
| 7 | `301a5e8` | test_docs_links 硬编码路径 cow_body_val→cow_body/v1 |

**共 7 个 commit，不是 8 个。** 我之前在 Phase 3 交付回复里误报为"8 个"（把 `4051a61` pre-existing 和后续的混在一起计数时出错）。实际 `git log --oneline | wc -l` 确认 7 个。已修正。
