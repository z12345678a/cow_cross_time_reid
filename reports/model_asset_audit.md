# CowCrossTime-ReID 模型资产盘点报告

- 盘点日期：2026-12-16
- 盘点范围：`/data1/cow_multiview_new/cow_cross_time_reid/` 及其子目录（只读，不加载权重、不占用 GPU）
- 盘点方法：`find / Glob` 定位权重文件 → 读取 `models/registry.yaml` / `configs/models/*.yaml` / 训练日志 / 实验产物 → 统计 gallery / features 目录 → Grep 推理链路入口
- 约束：**未**加载任何 `.pt/.pth/.onnx` 到内存；**未**运行任何训练或推理脚本；仅读取文件元数据、YAML、CSV、Markdown。

---

## 1. 权重文件全量清单（去重前共 16 个实体文件，去重后 11 个独立权重）

| # | 绝对路径 | 大小 | 修改时间 | registry 登记名 | registry 状态 | SHA256 已登记 |
|---|---|---:|---|---|---|---|
| W1 | `models/ear_tag/eartag_yolov8n.pt` | 6.16 MB | 2026-12-02 | `eartag_det_yolov8n` | **baseline** | ✅ bee7f8… |
| W2 | `models/cow_segmentation/cow_yolov8s.pt` | 21.49 MB | 2026-11-29 | `cow_det_yolov8s` | candidate | ✅ b474b9… |
| W3 | `models/cow_segmentation/cow_yolov8s.onnx` | 43.15 MB | 2026-12-08 | `cow_seg_yolov8s_onnx_candidate` | candidate | ✅ 8f5901… |
| W4 | `models/cow_segmentation/yolov8s_best.pt` | 21.48 MB | 2026-12-08 | `cow_seg_yolov8s_best_candidate` | candidate | ✅ d08212… |
| W5 | `models/cow_segmentation/yolov8s_best.onnx` | 43.15 MB | 2026-12-08 | `cow_seg_yolov8s_best_onnx_candidate` | candidate | ✅ 1b8c21… |
| W6 | `models/reid/reid_multiview_legacy.pth` | 44.22 MB | 2026-10-25 | `reid_multiview_legacy` | **legacy_reference (禁止使用)** | ✅ 39c66e… |
| W7 | `external/yolov8s-seg.pt` | 22.81 MB | 2026-12-09 | `cow_seg_yolov8s_seg_mainline` | **baseline** | ✅ 0bac07… |
| W8 | `external/yolov8-cow-segmentation/yolov8n.pt` | 6.25 MB | 2026-12-09 | `cow_det_yolov8n_candidate` | candidate | ✅ f59b3d… |
| W9 | `external/yolov8-cow-segmentation/yolov8n-seg.pt` | 6.74 MB | 2026-12-09 | `cow_seg_yolov8n_seg_candidate` | candidate | ✅ a7cd8f… |
| W10 | `external/yolov8-cow-segmentation/runs/segment/train-2/weights/best.pt` | 6.46 MB | 2026-12-09 | `cow_seg_train2_best_candidate` | candidate | ✅ e41805… |
| W11 | `archive/disputed_scripts/09_reid_baseline/best_model.pth` | 94.04 MB | 2026-12-09 | ❌ **未登记**（仅在 `evaluation_report.md` 中出现） | — | — |

> 注：`archive/old_versions/models_detector/` 下的 5 个 `.pt/.onnx` 均为上述 W2~W5 的字节级拷贝（通过 `registry.yaml` 的 `source.sha256_before_copy` 可确认），不再单独列出。

---

## 2. 分模块盘点

### 2.1 耳标检测模型（Ear Tag Detection）
- **入口**：`configs/models/eartag_det.yaml`
- **权重**：W1 `models/ear_tag/eartag_yolov8n.pt`
- **架构**：YOLOv8n, nc=1 (ear_tag), imgsz=1920
- **训练来源**：`cow_ear_tag_detection` 项目；数据集 ear_tag_v1（train 2778 / val 682 / test 1438）；yolov8n.pt 预训练，80 epochs, batch=4, patience=15
- **已验证指标（EXP-0001）**：test split (11_2+11_3)
  - mAP50 = **0.9246**, mAP50-95 = **0.6492**
  - precision = 0.8550, recall = 0.8451
- **状态**：✅ baseline，**可直接用于耳标检测**。来源项目的 YOLOv8n 权重 SHA256 拷贝前后一致。
- **ONNX / TensorRT / OpenVINO 等部署格式**：未导出。
- **限制**：imgsz=1920 较大，实时性需实测；仅在来源项目的 11_2+11_3 test split 上复测过，跨场景泛化未见系统评估。

### 2.2 奶牛检测模型（Cow Body Detection — BBox，非实例分割）
- **权重**：W2 `models/cow_segmentation/cow_yolov8s.pt`
- **架构**：YOLOv8s, nc=1 (cow), imgsz=960→1280 (config 中)
- **训练来源**：来源项目 cow_multiview_new；数据集 cow_det（train 144 / val 37，**数据集规模极小**）；yolov8s_local.pt 预训练，50 epochs, batch=8
- **指标**：来源项目 val mAP50=0.948, mAP50-95=0.533；**未在本场景复测**
- **状态**：⚠️ **candidate**，registry 明确写道"仅候选，M0-2 标注完成后重新评估才能验收"。`experiments/registry.csv` 中 M0-2 仍是 `awaiting_annotation`。
- **其他候选**：
  - W3/ONNX 导出版本，`verified=false`
  - W8 `yolov8n.pt` 另一个来源的 cow 检测，`verified=false`

### 2.3 奶牛实例分割模型（Cow Instance Segmentation）
- **主线 baseline 权重**：W7 `external/yolov8s-seg.pt`
- **架构**：YOLOv8s-seg（Ultralytics COCO 预训练权重，100 类）
- **训练来源**：**未知**。registry 中 dataset / args / metrics 全部为 unknown。`index.py` 注释写着 `cow=19`，暗示只是把 COCO 里的 cow 类别抽出来直接用，没有在本数据集上做 fine-tune。
- **实际被谁使用**：`scripts/phase_c_association/03_build_confirmed_gallery_9_26.py` 硬编码 `SEG_MODEL = PROJECT / "external/yolov8s-seg.pt"`，直接用它生成 gallery。
- **评估**：未见任何 mAP / IoU / mask quality 正式数字。`m0_20_seg_10image_compare.py` 做了 10 张图的 A/B 对比（A=本检测+手动 mask，B=yolov8s-seg），但没有量化报告。
- **候选**：
  - W9 `yolov8n-seg.pt`（外部仓库自带）
  - W10 `runs/segment/train-2/weights/best.pt`（外部 Notebook 在本地 cow 数据上训练的 nano 版）
  - W4 `yolov8s_best.pt`（另一个 s-seg 训练 run，来源不明）
- **状态**：⚠️ **baseline 注册了，但实际上是未 fine-tune 的 COCO 通用权重，没有 cow 场景验证指标**。这是当前最大的能力黑洞。

### 2.4 外观特征 / ReID 模型（Embedding）
本项目存在 **两套** ReID 资产，均为"第一轮 baseline 实验"性质：

#### (a) 历史 legacy 权重 —— **禁用**
- **权重**：W6 `models/reid/reid_multiview_legacy.pth`
- **架构**：ResNet18 backbone + 投影头（state_dict keys: `backbone` 120 tensors + `proj` 9 tensors）
- **训练数据 / 指标**：**unknown**。registry 明确标注 `usage: 禁止用于当前单视角 ReID 实验，仅保留以便追溯历史结果`。

#### (b) 9_26 baseline 训练产物 —— **仅 archive 有，主线脚本硬编码路径不存在**
- **权重文件实际位置**：W11 `archive/disputed_scripts/09_reid_baseline/best_model.pth`（94.04 MB）
- **训练脚本**：`scripts/phase_d_features/05_train_reid_baseline.py`
- **架构**：ResNet50 (ImageNet1K_V1 预训练) → 去掉池化/FC → GeM 池化 (p=3.0) → BNNeck → Linear 512 → classifier；BN Neck 评估时 L2 归一化
- **损失**：Cross Entropy (label_smoothing=0.1) + Batch Hard Triplet (margin=0.3, euclidean_on_l2)
- **优化**：AdamW, lr=3e-4, wd=5e-4, cosine warmup 5 epochs
- **训练**：60 epochs, PK sampling P=6 K=4 (batch=24), AMP, 输入 256×256
- **最佳 epoch**：25（按 val mAP 选）
- **Track-disjoint 验证集指标**（同 train manifest 数据划分）：
  - 全部验证集：Rank-1 = **0.8438**，mAP = **0.8566**
  - 高质量子集：Rank-1 = **0.9677**，mAP = **0.9684**
  - 现有 1-NN 特征 baseline（旧 features.npz）的对照：全部 R1=0.7344 / mAP=0.6365；高质量 R1=0.9032 / mAP=0.7255
- **训练数据规模**：仅 **13 个身份、138 个训练样本**，验证样本 64。
- **混淆严重**：0696 → 1006 (2 次)、0675 / 0699 等低质量身份训练样本极少。
- **严重问题 1 —— 所有权重位置不一致**：
  - 评估脚本 `scripts/phase_e_evaluation/02_evaluate_cross_date_9_26.py:45` 写死 `WEIGHTS = PROJECT / "outputs/09_reid_baseline/best_model.pth"`
  - 实际文件在 `archive/disputed_scripts/09_reid_baseline/best_model.pth`
  - `outputs/09_reid_baseline/` 目录 **不存在**
  - 意味着 cross-date 评估脚本**现在跑不起来**
- **严重问题 2 —— registry.yaml 未登记**：W11 没有在 `models/registry.yaml` 中登记；`checkpoint_inspection` 字段只存在于 legacy。
- **严重问题 3 —— backbone num_classes ≠ 最终使用身份数**：ReIDModel 最后一层 `classifier = nn.Linear(embedding_dim, num_classes, ...)`，训练时 num_classes=13；加载 checkpoint 用于推理时，代码（`02_evaluate_cross_date_9_26.py` 也可见）必须**只取 backbone + BNNeck + embed**，**丢弃 classifier**，才能对 gallery 的 35+ 身份做 512-dim embedding。这个"推理只取前半段"的逻辑在训练脚本 eval 函数里有，但没有独立封装好的 `extract_embedding()` 模块级 API。

### 2.5 其他模型
- OCR / Ear ID 识别模型：**未找到独立权重文件**。耳标识别似乎是用 OCR 逻辑（`ocr_conf` 字段存在于 gallery manifest），但对应模型未在本项目内。
- 跟踪器：无自研 DeepSORT / ByteTrack / Bot-SORT 等权重。archive 里有 `m0_14_tracking_pilot.py` / `m0_15_tracker_compare.py` 做过 Kalman / 匈牙利算法的逻辑验证，但没有一个 mainline 可跑的 tracker。
- 帧级特征（旧 features.npz）：`data/features/9_25/index/features.npz`、`data/features/9_25_expanded/index/features.npz` 是 archive 项目 `m1_3_phase_d_visual_database` 的产物，来源模型架构未知（可能不是 ReID baseline）。这些特征在 ReID baseline 评估中作为 1-NN 对照使用过，但不适合当最终系统的特征库。

---

## 3. 训练配置 / 日志 / 验证指标的可追溯性

| 模块 | 有 YAML 配置 | 有训练日志 CSV | 有验证指标 | 指标来源可核验 |
|---|---|---|---|---|
| 耳标检测 W1 | ✅ `configs/models/eartag_det.yaml` | ❌（来源项目） | ✅ mAP50/95=0.9246/0.6492 | ✅ EXP-0001 复测 |
| 奶牛检测 W2 | ✅ `configs/models/cow_det.yaml` | ❌（来源项目） | ❌ 未复测 | ❌ |
| 分割 W7 (mainline) | ❌（无独立分割配置文件） | ❌ | ❌ | ❌ 未知来源的 COCO 权重 |
| ReID baseline W11 | ✅ `training_config.yaml` | ✅ `training_log.csv` | ✅ R1=0.8438 / mAP=0.8566 | ✅ 本项目内 Track-disjoint 划分可重建 |
| ReID legacy W6 | ❌ | ❌ | ❌ | ❌ unknown |

---

## 4. 身份图库 / Ear ID / 特征索引状态

### 4.1 Ear ID 注册
- `data/identity/cow_identity.csv` + `annotations/identity_registry.csv` + `annotations/identity_anchors.csv` 构成身份登记三元组。
- `annotations/identity_anchors.csv` 的 anchor 图像来源：通过耳标检测器 W1 + OCR pipeline 从视频帧中自动抽取 → 人工核验。

### 4.2 Gallery（候选训练图库）
- 路径：`data/gallery/images/<date>-<cam>_<ear_id>/` + `data/gallery/masks/...`
- `data/gallery/gallery_manifest.csv`：157 条
  - review_decision = "approved" 的条目：**94 条**
  - 日期覆盖：**只有 2 天视频**（2025-09-25、2025-09-26）
  - 没有跨月份 / 跨季节 / 跨摄像机视角的样本
- `data/identity_gallery/index.csv`：94 条记录，35 个唯一 Ear ID（含 42 个目录但其中有些没有有效样本）
- **Mask 覆盖**：gallery 里只有 `review_decision = "ok"` 且 `mask_path` 存在的才算可靠分割 → 抽样可见 B_crop_only / seg_bad 也进了 gallery（只有 crop 没有 mask）。

### 4.3 Feature Bank / 特征索引
- 存在老的 `.npz`：`data/features/9_25/index/features.npz`、`data/features/9_25_expanded/index/features.npz` 等（来自 archive 的 visual database，模型架构未知）
- **没有** ReID baseline W11 跑过的 gallery embedding 矩阵（即 `gallery_embeddings.npy` + `gallery_labels.npy` 形式的特征库）
- **没有** FAISS / Annoy / HNSW 等近似最近邻索引文件
- **没有** 把 W11 的 ReID 模型和 gallery 结合成"预构建好的检索库"的 pipeline

### 4.4 训练数据划分
- ReID baseline 使用 Track-disjoint 划分（同一只奶牛的同一 Track 不会同时出现在 train 和 val）
- 训练样本 138 / 验证样本 64，规模极小
- 跨日期测试（02_evaluate_cross_date_9_26.py）打算用 W11，但脚本硬编码路径不存在

---

## 5. 视频推理链路完整性检查

你的最终目标链路：**视频帧 → 奶牛分割 → 特征提取 → 身份匹配 → 跨帧身份关联 → 输出带编号视频**

| 环节 | 状态 | 代码/资产证据 |
|---|---|---|
| (1) 视频读取 | ✅ 有能力 | 多处脚本使用 cv2.VideoCapture（archive 里 10 个文件），但没有单独的"video loader"模块 |
| (2) 奶牛分割 | ⚠️ 有 baseline 权重但未验证 | W7 `yolov8s-seg.pt`（COCO 通用权重，**未 fine-tune**）。没有 fine-tune 自训分割权重在本场景上的 mAP |
| (3) 耳标检测 | ✅ 有 | W1 baseline，mAP50=0.9246 |
| (4) 耳标 OCR → Ear ID | ❌ 无独立权重/模块 | OCR conf 字段出现在 gallery manifest 中，但 OCR 模型本身不在本项目；需要追溯 `cow_ear_tag_detection` 项目 |
| (5) ReID 特征提取 | ⚠️ 有 baseline 训练产物但脚本断裂 | W11 best_model.pth 存在于 archive，但 registry 未登记，评估脚本硬编码路径不存在；模型结构 forward classifier 层训练时是 13 类，推理需**截断**只保留 embedding head，这一步只有训练脚本内部隐式实现，没有模块级 API |
| (6) Gallery 匹配检索 | ❌ 无 | 没有"加载 gallery 图片 → 用 ReID 提取 512 维 → 构建 ANN 索引 → 匹配 Ear ID"的成品 pipeline |
| (7) 跨帧跟踪 | ❌ 无 mainline | archive 有 tracking_pilot / tracker_compare 做 Kalman + Hungarian 验证，但没有 mainline tracker 模块；没有 DeepSORT/ByteTrack/BoT-SORT |
| (8) 视频写出 + 渲染编号 | ❌ 无主流程 | 没有"cv2.VideoWriter 叠加 bbox + Ear ID + Unknown"的代码；archive 里有局部 overlay 参考 |

**结论：现有代码无法直接串联成完整的视频推理流程。** 主要断点有 4 个：(4) OCR 模型缺失、(5) ReID 推理 API 未封装、(6) gallery 构建 + 检索 pipeline 缺失、(7) tracker 缺失。

---

## 6. 最终回答

### A. 目前已经训练完成、可以直接使用的权重有哪些？

只有 **2 个具备"直接可用"条件**：

1. **耳标检测 YOLOv8n（W1）**
   - 状态：registry 标记 baseline + M0-1 复测通过（EXP-0001）
   - 指标：mAP50=0.9246, mAP50-95=0.6492
   - 可直接用于：耳标检测（Ear ID 读取入口）

2. **ReID baseline ResNet50+GeM best_model.pth（W11）** —— 条件可用
   - 状态：**有训练产物 + 独立评估报告，但 registry 未登记，评估脚本硬编码路径错误**
   - 指标：Track-disjoint val Rank-1=0.8438, mAP=0.8566
   - 条件：需要修复路径 → 把 checkpoint 迁移到 `outputs/09_reid_baseline/best_model.pth`（或改评估脚本路径），并在推理时**截断 classifier 层只取 512-dim embedding head**
   - 限制：13 类训练，样本量小，泛化能力存疑

另外有 1 个"实际上被主线脚本用"的权重，但不具备严谨的训练/验证证据：
- **yolov8s-seg.pt（W7）**—— 被 phase_c_association 的 gallery 构建脚本直接用来做分割，但它本质是 COCO 预训练的 YOLOv8s-seg，不是在奶牛场景上 fine-tune 的。registry 里 dataset / args / metrics 全是 unknown。用它能跑通流程，但分割质量可能不够好。

### B. 哪些模块只有代码或数据，还没有正式模型？

| 模块 | 现状 |
|---|---|
| 奶牛实例分割（fine-tune 版） | W7 是 COCO 通用权重，非自训；W4/W9/W10 都是 candidate 未验证；**没有 cow 场景自训分割权重的 mAP / IoU 指标** |
| 奶牛检测 BBox（fine-tune 版） | W2 训练集只有 144 张，未在本场景复测；M0-2 实验还在 awaiting_annotation |
| OCR / Ear ID 识别 | 耳标"检测"有 W1，但检测到耳标之后"读具体数字"的 OCR 模型不在本项目里 |
| 跨帧 Tracker | archive 里有 Kalman+Hungarian 逻辑代码（tracking_pilot / tracker_compare），但没有 mainline tracker 模块 |
| Gallery 特征库 + ANN 索引 | 旧的 features.npz 不是 ReID baseline 产出；ReID baseline W11 从未在 gallery 上批量提取 512-dim 特征并构建索引 |
| Video Inference Mainline | 没有单一入口脚本把"读取视频 → 分割 → ReID → 匹配 → 跟踪 → 输出"串起来 |

### C. 距离最终可交付系统还缺少什么？

按优先级排序：

1. **分割模型在奶牛场景上的 fine-tune + 验证指标**
   - W7 是 COCO 通用权重，置信度存疑；需要用 `external/yolov8-cow-segmentation/` 的数据重新训练一个 YOLOv8s-seg，在 gallery 的 mask 质量上给出 mAP50 / mask IoU
2. **ReID baseline 修复 + 推理 API 封装**
   - 把 W11 从 archive 迁到 outputs 或修改脚本路径并注册到 registry
   - 写一个独立的 `extract_embedding()` 函数 / 模块，封装 ResNet50+GeM 的推理逻辑（输入 masked crop，输出 L2 归一化的 512 维），丢弃 13 类 classifier
3. **Gallery Embedding Bank + 检索**
   - 用修复好的 ReID 模型，对 `data/gallery/images/*/*/cow_crop.jpg`（masked 256×256）批量提取 512 维 embedding
   - 构建 FAISS / numpy cosine 索引，存成 `.npz` / `.index`
4. **跨帧 Tracker**
   - 选一个（DeepSORT 最轻量，ByteTrack 效果好，BoT-SORT 最新），把 seg bbox 输出喂进去
5. **OCR 接入**
   - 追溯 `cow_ear_tag_detection` 项目，拿 OCR 模型；或评估 Tesseract/PaddleOCR 在本场景的可行性
6. **Video Inference Mainline**
   - 写一个 `scripts/video_infer.py`（或类似名），把上述 1~5 串起来，输入 mp4 → 输出带 Ear ID/Unknown 的标注视频
7. **性能与泛化评估**
   - 至少在跨日期、跨视角（9_25 vs 9_26）上跑一次端到端评估，给出 Rank-1 / mAP / TrackID consistency / 帧率

### D. 推荐的最短实现路线

从今天到可交付（具备"输入视频 → 输出带编号视频"的端到端能力，允许置信度低时输出 Unknown）的最短路线：

**路线：先跑通端到端，再逐步替换弱点模块**

| 步骤 | 工作 | 依赖 | 预计工作量 |
|---|---|---|---|
| ① | 修复 ReID baseline 路径 + registry 登记 + 封装 `extract_embedding()` | W11 + `05_train_reid_baseline.py` | 0.5 天 |
| ② | 用 W7（先不 fine-tune）+ OCR pipeline + ① 的 ReID，跑一遍 `data/gallery/images/*` → 生成 `gallery_embeddings.npz` | ① + gallery manifest | 0.5 天 |
| ③ | 实现 DeepSORT 跟踪器（代码成熟量小，150 行可移植） | seg 输出 bbox | 0.5 天 |
| ④ | 写 `scripts/infer_video.py` 主流程 | ①②③ + W1 + W7 | 1 天 |
| ⑤ | 在 9_25 / 9_26 视频上跑一次端到端，输出带标注 mp4，人工抽 5 分钟片段看效果 | ④ | 0.5 天 |
| ⑥ | （并行）开始 fine-tune 真正的 YOLOv8s-seg 奶牛分割模型，替换 W7 | `external/yolov8-cow-segmentation/` + gallery | 1~2 天（GPU） |

**总计：先交付"可运行原型"约 3 天，再花 1~2 天替换分割模型。**

**原则：**
- **先跑通、后优化**。W7 虽然没 fine-tune 但大概率能检测出奶牛 mask，先用它把整条链路打通，再替换成自训权重
- **ReID baseline 样本量极小（13 类 138 样本），但 Rank-1 0.84 说明特征可分性存在**。可先接入，后续用跨日期数据回灌重训
- **Unknown 输出机制必须做**：ReID cosine 距离低于阈值 → Unknown；分割置信度低于阈值 → Unknown；耳标检测不到 → Unknown
- **不要等所有模块都完美了再写主流程**，否则每个模块都不会被真正测试到

---

## 附录：权重 SHA256 完整性摘要（用于迁移校验）

registry 登记的 10 条权重 + archive 的 W11 未登记：

```
bee7f8eba8bde9d97f9f8dbec54dbce7426420cbee98e42144f5504b9b73736b  models/ear_tag/eartag_yolov8n.pt
b474b94466de009d16abaa67a947aeaddbfc66a7d6689ee1619746fc9408310b  models/cow_segmentation/cow_yolov8s.pt
8f5901c879e584b681176d4d874882ea986491a917a304d361f3212d6ae08d8a  models/cow_segmentation/cow_yolov8s.onnx
d08212315c4a7e17bd5ca54010393869fe2e542bd1785c9eec60c7402289296d  models/cow_segmentation/yolov8s_best.pt
1b8c21817a0f3d5fd57d91d93e53f98fa1af41dbdcf79842718cff9769a64c78  models/cow_segmentation/yolov8s_best.onnx
39c66e71c17e06af4bf0ea550fb3577af20dad09561af1007c5fa1eef077126d  models/reid/reid_multiview_legacy.pth
0bac0770b55e5eb5b76a61bc535673288dcec36c2bc0cd25ee0d584c632f3413  external/yolov8s-seg.pt
f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36  external/yolov8-cow-segmentation/yolov8n.pt
a7cd8f929e1903d78a12a48efecab430209f18dc46cb96c3599a5980c63c423c  external/yolov8-cow-segmentation/yolov8n-seg.pt
e418051fc70b40a5f1abf72c001453da9f0f25730f78f321c1f9914773168a56  external/yolov8-cow-segmentation/runs/segment/train-2/weights/best.pt
（W11 archive/disputed_scripts/09_reid_baseline/best_model.pth 未登记，SHA256 需先在目标文件上 sha256sum 再与 94.04 MB 文件比对）
```
