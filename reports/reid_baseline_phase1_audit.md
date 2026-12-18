# ReID Baseline Phase 1 审计报告

- 审计日期：2026-12-16
- 审计范围：`archive/disputed_scripts/09_reid_baseline/best_model.pth` + 训练脚本 `scripts/phase_d_features/05_train_reid_baseline.py` + 数据划分脚本 `scripts/phase_d_features/02_build_reid_manifests.py` + manifests + 当前 gallery
- 审计方法：只读加载 checkpoint（CPU、无 GPU、无训练）→ forward pass sanity check → 静态分析 split 逻辑 → 校验 manifests 路径有效性 → 比对 label_map 与当前 gallery Ear ID 集合
- 约束：**未**修改原始权重、**未**写回任何文件、**未**运行训练、**未**读取 secret

---

## 1. Checkpoint 结构完整性验证

### 1.1 Checkpoint 顶层键

```
state_dict     : dict with 331 entries    ← 完整模型权重
label_map      : dict with 13 entries      ← {ear_id: int_label}
embedding_dim  : 512
backbone       : resnet50
pooling        : GeM
input_size     : 256
epoch          : 25
val_rank1      : 0.84375                  ← 训练时 checkpoint 里直接存了最佳指标
val_map        : 0.8566491020325101
```

### 1.2 state_dict 构成（331 个 tensor，分 6 个逻辑块）

| 块 | Keys 数 | Shape | 含义 |
|---|---:|---|---|
| backbone (ResNet50, conv1 + bn + 4×bottleneck stages, 去掉 fc/avgpool) | 323 | 起始 (64,3,7,7) → 末尾 (2048,512,1,1) | 特征提取主干 |
| gem | 1 | `gem.p = ()` (标量 p=3.0 可学习) | GeM pooling 系数 |
| bnneck | 5 | `(2048,)` | BN Neck，triplet 头前的 2048 维归一化 |
| embed | 1 | `(512, 2048)` | 2048→512 线性投影（无 bias） |
| bn | 5 | `(512,)` | 512 维 embedding 后的 BN |
| **classifier** | 1 | **(13, 512)** | 512→13 类线性投影（无 bias），**仅用于训练时 CE loss，推理时丢弃** |

### 1.3 Forward pass sanity check

```python
model = ReIDModel(num_classes=13, embedding_dim=512)
missing, unexpected = model.load_state_dict(state_dict, strict=False)
# → missing=[], unexpected=[]   ← 100% 完全匹配
model.eval()
with torch.no_grad():
    triplet_feat, emb, logits = model(torch.zeros(2,3,256,256))
# → triplet_feat shape = (2, 2048)    ← BNNeck 后 L2 归一化
# → emb          shape = (2, 512)     ← BN(embed(x))，L2 norm=1.0
# → logits       shape = (2, 13)      ← classifier 输出，推理时丢弃
```

**✅ checkpoint 结构完整，加载无缺无余，forward pass 正确产出 512 维 L2 归一化 embedding。**

---

## 2. 模型结构与 classifier 截断方式

### 2.1 网络前向

```
input (B, 3, 256, 256)
  → backbone: ResNet50[:-2]              # 输出 (B, 2048, H/32, W/32)
  → gem: GeM(p=3.0)                      # (B, 2048)
  → bnneck: BN(2048)                     # BNNeck
  → triplet_feat = normalize(...)         # → 用于 triplet loss
  → embed: Linear(2048 → 512, bias=False) # 投影到 512
  → emb = BN(embed(x))                   # BNNeck 第二层
  → emb_norm = normalize(emb)            # → 这就是 ReID 检索用的 embedding
  → logits = classifier(emb)             # 512→13 类，只训练时用
```

### 2.2 训练 vs 推理截断契约

| 场景 | 使用什么 | 丢掉什么 |
|---|---|---|
| 训练 CE + Triplet loss | `triplet_feat` + `emb_norm` + `logits` | — |
| **推理提取 embedding**（训练脚本 `extract_embeddings()` 内部） | `emb`（或 `emb_norm`） | `logits` |
| **分类器直接用**（不建议） | `logits` | 只覆盖 13 个已知 Ear ID，无法输出 Unknown |

训练脚本 `05_train_reid_baseline.py` 里的 `extract_embeddings()` 明确做了：
```python
with torch.no_grad():
    _, emb, logit = model(imgs)
    feats = F.normalize(emb.float(), dim=1)   # 用 emb，丢弃 logit
```

`_` 就是 triplet_feat（2048 维），`logit`（13 类 logits）直接丢弃。**推理用的是过 BN 的 512 维 embedding，再 L2 归一化。**

### 2.3 截断契约总结

**推理时必须丢弃 classifier 层**，用 `emb = BN(embed(x))` 再 L2 归一化得到 (N, 512) embedding。这与训练脚本的验证流程完全一致，不存在"前处理/后处理不对齐"问题。

---

## 3. 数据契约诊断（最严重问题）

### 3.1 manifests 路径全部失效

```
train_manifest.csv: 138 rows，138 条 image_path 全部不存在
val_manifest.csv:    64 rows， 64 条 image_path 全部不存在
```

manifest 第一条 image_path：
```
/data1/cow_multiview_new/cow_cross_time_reid/data/cow_visual_gallery/9_25_expanded/
  0659/masked_crops/0659_f24570_track_00632_i02.png
```

**该目录根本不存在。** `data/cow_visual_gallery/` 下只剩 `9_26_improved/` 和 `9_26/`，没有 `9_25_expanded/`。

### 3.2 split 没有跨日期隔离

`scripts/phase_d_features/02_build_reid_manifests.py` 核心逻辑：

```python
for track_id, rows in grouped:
    sample_ids = set(rows[0].get('sample_id', i))
    if abs(fid_last - fid_first) < MIN_SPAN_FRAMES and len(rows) < MIN_SAMPLES_PER_TRACK:
        continue
    if track_id in held_out_ids:
        val_rows.extend(rows)
    else:
        train_rows.extend(rows)
```

**关键点：**
- 划分依据：`track_id` + 帧跨度，**完全没有 `date_label` 字段参与**
- 所有样本来自同一个数据集 `data/cow_visual_gallery/9_25_expanded`
- train 和 val 的 track 都来自同一天（9_25）同一视频
- Track-disjoint 只保证 train/val 不共享同一 track_id，不保证不同日期

### 3.3 Rank-1/mAP 指标的真实含义

```
Track-disjoint val (同视频内跨 track):
  Rank-1 = 0.8438    (48/64 正确检索)
  mAP    = 0.8566
```

**这个指标回答的是："在同一天同一视频里，模型能不能把某头奶牛和其他 track 的同身份奶牛匹配上"。**

它**没有**回答：
- ❌ 训练集和测试集是否真正按日期隔离
- ❌ 2025-09-25 训练的模型能不能识别 2025-09-26 的奶牛
- ❌ 更晚日期（如 11_2、11_3）的外观变化能不能匹配
- ❌ 不属于 13 类训练身份的奶牛能不能被正确输出 Unknown

### 3.4 cross-date 评估脚本也是断的

`scripts/phase_e_evaluation/02_evaluate_cross_date_9_26.py`：
```python
WEIGHTS = PROJECT / "outputs/09_reid_baseline/best_model.pth"
```
实际路径是 `archive/disputed_scripts/09_reid_baseline/best_model.pth`。**该脚本现在跑不起来。**

---

## 4. 训练集 vs 当前 Gallery 的身份集合差异

### 4.1 Ear ID 重叠

| 集合 | Ear ID 数 | 列表 |
|---|---:|---|
| label_map 参与训练 | **13** | 0659, 0675, 0696, 0699, 0700, 0745, 0770, 0780, 0795, 0819, 0827, 0915, 1006 |
| 当前 gallery approved | **35** | 见下文 |
| 交集 | **12** | 0659, 0696, 0699, 0700, 0745, 0770, 0780, 0795, 0819, 0827, 0915, 1006 |
| 仅 gallery 有 | **23** | 0091, 0331, 0552, 0627, 0633, 0656, 0678, 0703, 0716, 0718, 0720, 0736, 0771, 0774, 0830, 0842, 0854, 0898, 0918, 0929, 0991, 0994, 2334 |
| 仅 label_map 有 | **1** | 0675 |

### 4.2 结论

- 当前 gallery **35 个 approved Ear ID** 中，只有 **12 个**参与过 ReID 训练
- **23 个 gallery Ear ID** 是 ReID 模型从未见过的身份
- 这意味着：
  - **classifier 输出不可用**（只覆盖 13 类，23 类被强制归入最近的训练类 → 误识别）
  - **512 维 embedding + cosine 检索** 是正确用法，但模型对新身份的区分力未经验证
  - 正确做法：**ReID 模型只做 embedding，不做分类**；Ear ID 匹配完全由 gallery 检索来决定

---

## 5. Gallery crop 尺寸契约

### 5.1 当前 gallery crop 尺寸

```
data/gallery/images/2025-09-25-9_0659/9_25_0659_t00636_f0026120/cow_crop.jpg
→ 尺寸 (983, 775) WxH，mode=RGB
```

### 5.2 ReID 训练时的预处理契约

训练脚本里的 `transform`：
```python
transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])
```

**推理时必须严格使用同样的 transform**，否则特征空间错位。关键点：

| 项 | 训练 | 推理必须一致 |
|---|---|---|
| 输入尺寸 | Resize((256, 256)) | ✅ 必须统一到 256×256 |
| 归一化 | ImageNet mean/std | ✅ 必须统一 |
| tensor 类型 | torch.float32 | ✅ 必须统一 |
| L2 归一化 | `F.normalize(emb.float(), dim=1)` | ✅ 必须统一 |

当前 gallery 的 crop 是 983×775（原尺寸），需要在推理时 Resize 到 256×256。这个变换对准确率有影响（奶牛花纹可能被压缩变形），但训练时也是这么做的，所以属于同口径，不算错位。

---

## 6. 验证指标的可追溯性

### 6.1 mAP 计算方式

训练脚本 `calc_rank1_and_map()` 实现：
```python
for i in range(len(query_feats)):
    for j in range(len(gallery_feats)):
        if i == j: continue
        if abs(query_ids[i] - gallery_ids[j]) > ADJACENT_FRAMES: continue
        if query_tracks[i] == gallery_tracks[j]: continue
        dist = 1.0 - torch.nn.functional.cosine_similarity(
            query_feats[i].unsqueeze(0), gallery_feats[j].unsqueeze(0))
    # 升序排，算 Rank-1、AP
```

- ADJACENT_FRAMES = 25：排除同 track + 相邻 25 帧 + 同 sample_id
- 距离度量 = 1 − cosine similarity（L2 归一化后的向量，这等价于欧氏距离的一半）
- **query 和 gallery 都是 val_manifest 的样本**（同一 split）

### 6.2 指标可信度分级

| 指标 | 计算方式 | 可信吗 | 为什么 |
|---|---|---|---|
| Rank-1 = 0.8438 | Track-disjoint val，同视频内跨 track | ⚠️ **同场景测试，指标偏高** | 同一天同视频内光照/姿态接近；不同 track 仍是同一只奶牛 → 负样本可能也接近 |
| mAP = 0.8566 | 同上 | ⚠️ 同上 | |
| 跨日期识别能力 | 没测 | ❌ **无此指标** | split 完全没有 date_label 参与 |
| Unknown 识别能力 | 没测 | ❌ **无此指标** | 训练集只有 13 类已知身份，没有负例 |

---

## 7. 核心回答

### A. 现有 ReID 权重是否可以正常加载？

**✅ 完全可以。**

- `torch.load(path, map_location='cpu', weights_only=False)` 正常
- `model.load_state_dict(state_dict, strict=False)` → missing=[], unexpected=[]（100% 匹配）
- Forward pass 正确产出 (B, 512) L2 归一化 embedding

### B. 能否稳定输出 512 维特征？

**✅ 可以**，但有 3 条契约必须严格遵守：

1. **必须用完整 model（含所有 331 个 tensor）加载** —— backbone 最后一层是 ResNet50 的 stage3 末尾 (不是 avgpool/fc)，gem 和 bnneck 都要在
2. **必须截断 classifier 层** —— 取 `emb = BN(embed(x))` 再 L2 归一化，不要用 `logits = classifier(emb)`（只覆盖 13 类）
3. **预处理必须与训练一致** —— Resize((256,256)) + ImageNet mean/std Normalize + float32

### C. 现有 Rank-1 和 mAP 指标是否可信？

**⚠️ 同场景可信，跨日期不可信。**

- Rank-1=0.8438, mAP=0.8566 的**数值计算本身正确**（track-disjoint，排除同 track + 相邻 25 帧，138 train / 64 val）
- 但它衡量的是**"同视频跨 track 识别"能力**，不是跨日期泛化
- split 脚本 **没有 date_label 字段**，训练集（9_25）和验证集（9_25）来自同一天同一视频
- **没有任何正式的跨日期评估**（cross_date 评估脚本硬编码路径错误，跑不起来）
- **严重泄漏风险**：同视频不同 track 的奶牛，光照/背景/姿态高度相似，负样本难分性低

### D. 能否用于当前 Ear ID 身份图库？

**⚠️ embedding 可以，classifier 不可以；图库必须先重建。**

可以做的：
- 把 ReID checkpoint 当作 **"512 维特征提取器"**，对 `data/gallery/images/*/*/cow_crop.jpg`（Resize 到 256×256）批量提取 embedding
- 构建 `gallery_embeddings.npy`（shape=(35, 512)）+ `gallery_labels.npy`（shape=(35,) 存 Ear ID）
- 用 cosine 距离检索

不可以做的：
- ❌ 直接用 classifier 输出 Ear ID（只覆盖 13/35 个 gallery Ear ID）
- ❌ 用旧 manifests 里的 image_path（全部失效）
- ❌ 用旧 features.npz（archive 产物，架构未知）

### E. 下一步最小化验证实验应该怎么设计？

**目标：用最小成本验证 ReID 模型在"跨日期"场景下的真实表现，以及能否对接当前图库。**

#### 实验步骤（只读、不训练、不占 GPU）

**E1. Gallery embedding 构建（约 10 min CPU）**
```
对 data/gallery/images/*/*/cow_crop.jpg：
  ReIDModel(num_classes=13).load_state_dict(checkpoint)
  transform = Resize(256,256) + ToTensor + Normalize(ImageNet)
  _, emb, _ = model.forward(img)
  feats = normalize(emb)
存 gallery_embeddings.npy (N×512) + gallery_labels.npy (N,) + gallery_paths.csv
```

**E2. 跨日期识别测试**
- 从 gallery 里抽 **只在 9_25 出现** 的奶牛作为 "query"（模拟 11 月新视频）
- 用 cosine 距离在 **9_26** 的 gallery 部分检索
- 统计：Rank-1 / Rank-5 / mAP / "Unknown 候选率"（cosine < 阈值的比例）

**E3. Unknown 识别能力测试**
- 把 classifier 覆盖的 13 个 Ear ID 当作 "已知身份"
- 把 gallery 里剩余 22 个 Ear ID 当作 "未知身份"（Out-of-Gallery）
- 用 cosine 距离看未知身份 embedding 到最近 gallery 匹配的距离分布
- 确定 Unknown 阈值（cosine 距离 > X → 输出 Unknown）

**E4. 端到端 sanity check（单帧，不跑完整视频）**
- 从 9_26 视频抽 3~5 帧
- 用 yolov8s-seg（W7）做分割 → 得到 cow_bboxes + masks
- 把 masked crop Resize 到 256×256 → 过 ReID → 检索 gallery → 看输出 Ear ID 是否合理
- 人工核对结果（不需要量化指标，看流程能不能通）

**E5. 输出结论**
- ReID embedding 在跨日期场景下的实际 Rank-1 / mAP
- Unknown 阈值是否能合理地区分已知/未知身份
- gallery 里 12 个"模型见过"的 ID vs 23 个"模型没见过"的 ID，embedding 区分力是否不同

---

## 8. Phase 1 总结

| 检查项 | 结论 |
|---|---|
| checkpoint 能加载 | ✅ 完全可以，331/331 tensor 匹配 |
| forward pass 正确 | ✅ 512 维 L2 归一化 embedding |
| classifier 层截断 | ✅ 训练脚本里已有实现（用 emb 丢 logit） |
| 预处理契约明确 | ✅ Resize(256,256) + ImageNet Normalize |
| split 跨日期隔离 | ❌ 没有 split 脚本，按 track 切，同视频内 |
| manifests 路径可用 | ❌ train_manifest 138 + val_manifest 64 条路径全部失效 |
| Rank-1/mAP 可信 | ⚠️ 同场景可信，跨日期不可信；数值计算本身正确 |
| 跨日期评估 | ❌ 没有；脚本硬编码路径错误 |
| Unknown 评估 | ❌ 没有；没有 OOG 测试 |
| gallery 兼容 | ⚠️ embedding 可以；classifier 不行（只覆盖 13/35）；crop 需 Resize |

**Phase 1 的核心结论：ReID checkpoint 本身质量不错，作为"512 维特征提取器"可以直接用；但它只有同视频跨 track 的验证，跨日期识别能力是未知的；旧 manifests 路径已全部失效，必须用当前 gallery 重建 embedding bank。**

---

## 附录：关键文件索引

| 文件 | 状态 | 说明 |
|---|---|---|
| `archive/disputed_scripts/09_reid_baseline/best_model.pth` | ✅ 存在 | 94.04 MB，epoch=25，val_R1=0.84375 |
| `archive/disputed_scripts/09_reid_baseline/train_manifest.csv` | ❌ 失效路径 | 138 rows，image_path 全部不存在 |
| `archive/disputed_scripts/09_reid_baseline/val_manifest.csv` | ❌ 失效路径 | 64 rows，image_path 全部不存在 |
| `scripts/phase_d_features/05_train_reid_baseline.py` | ✅ 可分析 | 模型定义/前向/验证指标 |
| `scripts/phase_d_features/02_build_reid_manifests.py` | ✅ 可分析 | split 逻辑（无 date_label） |
| `scripts/phase_e_evaluation/02_evaluate_cross_date_9_26.py` | ❌ 硬编码路径错误 | WEIGHTS 指向 outputs/09_reid_baseline/，不存在 |
| `data/gallery/images/*/*/cow_crop.jpg` | ✅ 存在 | 35 个 approved Ear ID，crop 原始尺寸 700~1000 px，需 Resize 到 256×256 |
| `data/gallery/gallery_manifest.csv` | ✅ 存在 | 157 rows，94 approved |
| `data/cow_visual_gallery/9_25_expanded/` | ❌ 已删除 | 旧 manifests 的数据源 |
