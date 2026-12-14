# CowCrossTime-ReID

基于**耳标身份锚定**与**视觉外观特征学习**的奶牛跨时间个体重识别系统。

## 五个研究阶段

```
Phase 1  耳钉身份登记
         ↓
Phase 2  奶牛感知（实例分割 + 独立牛体）
         ↓
Phase 3  身份关联与图库（Ear ID ↔ Cow Track → 正式身份图库）
         ↓
Phase 4  视觉特征学习与跨时间 ReID
         ↓
Phase 5  实验验证（跨日期 / 消融 / 泛化）
```

核心约束：Ear ID 是真实身份，Track ID 是视频内临时编号；宁可输出 `Unknown`，不可错认。

---

## 项目结构

```
cow_cross_time_reid/
│
├── src/cow_reid/          唯一正式 Python 包
│   ├── identity/          Phase 1 耳钉身份登记
│   ├── segmentation/      Phase 2 奶牛实例分割（待实现）
│   ├── association/       Phase 3 身份关联（待实现）
│   ├── gallery/           Phase 3 身份图库管理（待实现）
│   ├── features/          Phase 4 外观特征提取
│   ├── reid/              Phase 4 跨时间识别（待实现）
│   ├── evaluation/         Phase 5 实验评估（待实现）
│   ├── datasets/          数据集管理
│   ├── data/              数据清单
│   └── utils/             通用工具
│
├── scripts/               按 Phase 分类的命令行入口
│   ├── phase_a_identity/        Phase 1 脚本
│   ├── phase_b_segmentation/    Phase 2 脚本
│   ├── phase_c_association/     Phase 3 脚本
│   ├── phase_d_features/        Phase 4 脚本
│   └── phase_e_evaluation/      Phase 5 脚本
│
├── configs/               配置（相对路径 + ${ENV:...}）
├── data/                  正式数据资产（不入 Git 大文件）
├── models/                模型权重 + registry.yaml 登记表
├── experiments/           实验记录
├── outputs/               运行产物（不入 Git）
├── archive/               历史脚本与配置
├── docs/                  项目文档与规范
├── reports/               审计与阶段报告
├── tests/                 单元测试
│
├── .env.example
├── .gitignore
├── pyproject.toml
├── requirements.txt
├── README.md
└── LICENSE
```

---

## 当前状态

| 阶段 | 核心能力 | Python API | CLI 脚本 | 数据资产 |
|---|---|---|---|---|
| **Phase 1** 耳钉登记 | 身份注册表读取 | `cow_reid.identity.ear_tag_registry` | `scripts/phase_a_identity/` | `data/identity/` (42 IDs) |
| **Phase 2** 奶牛感知 | YOLOv8s-seg 分割 + 审核面板 | 待实现（`cow_reid.segmentation`） | `scripts/phase_b_segmentation/` | `outputs/stage3_seg_review/` |
| **Phase 3** 身份关联 | bind_ear_to_cow（藏在脚本中） | 待实现（`cow_reid.association` + `gallery`） | `scripts/phase_c_association/` | `data/gallery/` (202M, 156 rows) |
| **Phase 4** ReID | V2 预处理 | `cow_reid.features.preprocessing` | `scripts/phase_d_features/` | `data/features/` (320 NPZ) + `data/reid_v2/` (93M) |
| **Phase 5** 实验验证 | 跨日期评估（独立脚本） | 待实现（`cow_reid.evaluation`） | `scripts/phase_e_evaluation/` | `outputs/10_cross_date_925_926/` |

---

## 安装

```bash
conda create -n cow_reid python=3.10 -y
conda activate cow_reid
pip install -r requirements.txt
cp .env.example .env     # 按本机填写数据根目录和 COW_EAR_TAG_PROJECT_ROOT
```

## 配置

所有配置写相对路径 + `${...}` 占位符，由 `cow_reid.utils.config.load_config()` 统一解析。

| 文件 | 作用 |
|---|---|
| `configs/project.yaml` | 项目根、设备、种子、外部依赖 |
| `configs/paths.yaml` | 变量占位符参考 |
| `configs/datasets/cows_2026.yaml` | 7 视频元数据 + train/val/test 划分 |
| `configs/models/eartag_det.yaml` | 耳标检测权重（相对路径 + SHA256） |
| `configs/models/cow_det.yaml` | 奶牛检测权重（相对路径 + SHA256） |

环境变量（`.env`，不入 Git）：

| 变量 | 说明 | 默认 |
|---|---|---|
| `COW_VIDEO_ROOT` | 原始视频根 | — |
| `COW_EAR_TAG_PROJECT_ROOT` | 外部耳标项目路径（跨项目依赖） | `/data1/cow_multiview_new/cow_ear_tag_detection` |
| `COW_REID_DATA_ROOT` | 数据根 | `./data` |
| `COW_REID_MODEL_ROOT` | 权重根 | `./models` |
| `COW_REID_DEVICE` | GPU 编号，`-1` 为 CPU | `0` |
| `COW_REID_SEED` | 随机种子 | `42` |

## 测试

```bash
PYTHONPATH=src pytest tests -q        # 全量（36/36 已通过）
PYTHONPATH=src pytest tests/test_no_abs_paths.py -v
```

## 模型管理

所有权重由 `models/registry.yaml` 登记（SHA256、用途、来源、状态）。权重文件不入 Git，仅记录相对路径 + 校验和。

| 状态 | 含义 |
|---|---|
| `baseline` | 已验证、正式主线 |
| `candidate` | 实验中，未验收 |
| `legacy_reference` | 仅参考，禁止用于正式实验 |

## 外部项目依赖

| 项目 | 路径（由 `.env` 指定） | 用途 |
|---|---|---|
| `cow_ear_tag_detection` | `COW_EAR_TAG_PROJECT_ROOT` | 耳标检测、OCR、人工审核；本项目只读引用 |

交接清单：`$COW_EAR_TAG_PROJECT_ROOT/ear_id_candidates/shared/identity_registry.csv`

---

## 研究文档

| 文档 | 类型 |
|---|---|
| [技术实施方案](docs/技术实施方案.md) | 研究目标、技术路线、里程碑（冻结） |
| [工程规范](docs/工程规范.md) | 文档、数据、权重、实验与 Git 规则 |
| [ADR-0001](docs/adr/ADR-0001-项目独立化与协作架构.md) | 架构决策 |
| [标注规范](data/annotations/cow_body/v1/README_标注规范.md) | 奶牛身体 bbox 人工标注规则 |
| [Phase 1-3 审计与收敛报告](reports/refactor/) | 8 份源码/脚本/数据/模型/配置审计 + Phase 2/3 + Round 1 执行 |
| [五阶段主线映射审计](reports/refactor/phase4_five_phase_mapping.md) | 每阶段完整度评估 |

## 许可证

BSD 3-Clause License — 见 [LICENSE](LICENSE)。

牛舍监控数据属于生产数据，未经农场授权不得对外公开或上传公共仓库。
