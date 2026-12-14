# 五阶段主线映射审计

**执行日期**: 2026-12-14
**只读审计** — 不修改任何文件

## 映射规则

| 标签 | 含义 |
|---|---|
| Phase 1 | 耳钉身份登记（Ear ID Registration） |
| Phase 2 | 奶牛感知（Cow Perception） |
| Phase 3 | 身份关联与图库（Association & Gallery） |
| Phase 4 | 视觉特征学习与跨时间识别（Visual Re-identification） |
| Phase 5 | 实验验证（Experimental Validation） |
| UTILITY | 通用工具，服务多个阶段 |
| LEGACY | 历史产物，不在当前主线 |

---

## src/cow_reid/ 各文件映射（2026-12-14 Round 1 后）

| 文件 | 当前职责 | 阶段 | 对齐判断 |
|---|---|---|---|
| `__init__.py` | 版本号 + 模块文档 | UTILITY | ✅ |
| `utils/config.py` | Config + load_config + 占位符 + .env | UTILITY | ✅ 所有阶段都用 |
| `data/manifest.py` | sha256_file / read_csv / dataset_fingerprint | UTILITY + 数据索引 | ✅ |
| `datasets/audit.py` | 抽帧完整性审计 | Phase 2 辅助 | ✅ |
| `datasets/selection.py` | YOLO 预筛 + 分层抽样 + HTML 面板 | Phase 2 辅助 | ✅ |
| `identity/ear_tag_registry.py` | 身份注册表读取 + env 解析 | Phase 1 | ✅ |
| `features/preprocessing.py` | ReID V2 预处理（prepare_ab/read_mask/fit_image） | Phase 4 | ✅ |

**关键发现**：当前没有正式的 `segmentation/`、`association/`、`gallery/`、`reid/`、`evaluation/` 子模块。

---

## scripts/ 各脚本映射（20 个，按 phase 分类后）

### Phase 1 — 耳钉登记（1 个）
| 脚本 | 用途 |
|---|---|
| `phase_a_identity/build_926_ear_tag_registration.py` | 9_26 身份登记重建 + 人工确认证据生成 |

### Phase 2 — 奶牛感知（4 个）
| 脚本 | 用途 |
|---|---|
| `phase_b_segmentation/build_segmentation_review.py` | 实例分割人工审核面板 |
| `phase_b_segmentation/build_925_gallery_viewer.py` | 9_25 牛体样本人工浏览 |
| `phase_b_segmentation/build_gallery_review.py` | 扩展图库审核面板 |
| `phase_b_segmentation/validate_seg_review_decisions.py` | 分割审核结果校验 |

### Phase 3 — 身份关联与图库（7 个）
| 脚本 | 用途 |
|---|---|
| `phase_c_association/build_926_confirmed_gallery.py` | **核心**：Ear ID → Cow Track 绑定 → 正式图库 |
| `phase_c_association/build_926_gallery.py` | 9_26 视觉图库（不含 Ear ID） |
| `phase_c_association/build_identity_adjudication.py` | 身份仲裁辅助 |
| `phase_c_association/improve_926_head_binding.py` | 9_26 头部绑定改进 |
| `phase_c_association/recover_926_samples.py` | 9_26 样本恢复 |
| `phase_c_association/build_926_full_inspection.py` | 9_26 完整检查 |
| `phase_c_association/build_926_cross_date_queries.py` | 9_26 cross-date query 生成 |

### Phase 4 — ReID（6 个）
| 脚本 | 用途 |
|---|---|
| `phase_d_features/build_reid_v2_dataset.py` | ReID V2 数据集构建（preprocessing） |
| `phase_d_features/toy_baseline_reid.py` | 玩具基线 ResNet18 |
| `phase_d_features/train_reid_baseline.py` | ResNet50 + proj 训练 |
| `phase_d_features/build_reid_manifests.py` | ReID manifest 生成 |
| `phase_d_features/v2_migrate_data.py` | V2 数据迁移 |
| `phase_d_features/v2_run_guard.py` | V2 运行保护 |

### Phase 5 — 实验验证（2 个）
| 脚本 | 用途 |
|---|---|
| `phase_e_evaluation/evaluate_925_expanded_independent.py` | 9_25 独立身份识别评估 |
| `phase_e_evaluation/evaluate_926_cross_date.py` | **核心**：跨日期评估（9_25 图库 → 9_26 query） |

---

## data/ 资产映射

| 目录 | 大小 | 文件数 | 阶段 | 正式/中间 | 备注 |
|---|---|---|---|---|---|
| `identity/` | 32K | 4 | **Phase 1** | ✅ 正式 | 42 Ear IDs + 观察 + 关系 |
| `gallery/` | 202M | 471 | **Phase 3** | ✅ 正式 | 376 crop + 67 mask + manifest |
| `identity_gallery/` | 1.3M | 40 | **Phase 3** | ✅ 正式 | 94 row 精简索引（相对路径） |
| `features/` | 1.5M | 320 | **Phase 4** | ✅ 正式 | ReID NPZ 特征 |
| `reid_v2/` | 93M | 1510 | **Phase 4** | ✅ 冻结成品 | 1110 PNG + 7 manifest |
| `manifests/` | 2.6M | 5 | UTILITY | ✅ 正式 | registry + checksums |
| `annotations/` | 1.1G | 1066 | **Phase 2** | ✅ 正式 | 人工标注工作区 + 审核 |
| `images/` | 7.1G | 4898 | MULTI-PHASE | 原始 | 7 日期抽帧 |

---

## models/ + external/ 映射

| 权重 | 路径 | 状态 | 实际使用阶段 |
|---|---|---|---|
| eartag_yolov8n | models/ear_tag/ | **baseline** | **Phase 1**（mAP50=0.9246） |
| yolov8s-seg | external/ | **baseline** | **Phase 2**（主线分割） |
| cow_det_yolov8s | models/cow_segmentation/ | candidate | Phase 2 |
| yolov8n-seg | external/ | candidate | Phase 2 |
| yolov8n | external/ | candidate | Phase 2 |
| reid_multiview_legacy | models/reid/ | **legacy** | Phase 4（禁止使用） |

---

## 每阶段完整度评估

| 阶段 | 完整度 | 正式 Python API | CLI 脚本 | 数据资产 | 最大缺口 |
|---|---|---|---|---|---|
| **Phase 1** 耳钉登记 | 2/5 | `identity.ear_tag_registry` | build_926_ear_tag_registration | `data/identity/` | 缺检测/OCR 封装 + 人工审核页 |
| **Phase 2** 奶牛感知 | 2.5/5 | `datasets.audit` + `selection` | 4 个辅助脚本 | `outputs/stage3_seg_review/` | 缺统一 segmentation API |
| **Phase 3** 身份关联 | 2/5 | **—** | build_926_confirmed_gallery（核心） | `gallery/` (202M) | **bind_ear_to_cow 藏在脚本里**，无正式模块 |
| **Phase 4** ReID | 1.5/5 | `features.preprocessing` | 6 个脚本 | `features/` (320 NPZ) + `reid_v2/` | 缺 matcher/recognizer/Unknown |
| **Phase 5** 实验验证 | 1/5 | **—** | evaluate_925/926 | `outputs/10_cross_date/` | 缺统一验证框架 + 消融/泛化 |

---

## 最小改动路径（已完成）

| 轮次 | 动作 | 状态 |
|---|---|---|
| Phase 2 | 统一 `cow_reid` 包 + 清理 7 空壳 + 配置规范化 + registry 补全 10 条 | ✅ 已完成 |
| Phase 3 | 归档 D/C 脚本 + manifest 路径相对化 + LICENSE/pyproject.toml | ✅ 已完成 |
| Round 1 | `config.py` → `utils/config.py`, `io/manifest.py` → `data/manifest.py`, import 对齐 | ✅ 已完成 |
| Phase 4 | scripts 按 5 phase 分类 + README 重写 | ✅ 已完成 |

## 未来开发顺序

1. **Round 2**：从 build_926_confirmed_gallery.py 提取 `bind_ear_to_cow` → 新建 `association/` + `gallery/` 正式模块
2. **Phase 5**：正式开发 ReID 框架 + 评估框架
3. **apps/**：耳钉登记交互页面 + 牛体样本审核页面

---

## 不需要动的

- `data/identity/`, `data/gallery/`, `data/features/`, `data/reid_v2/` — 正式数据资产
- `models/`, `external/` — 模型权重
- `outputs/stage3_seg_review/`, `outputs/formal_update_20261210T200850/` — 审核证据 + 冻结备份
- `archive/` — 历史归档
