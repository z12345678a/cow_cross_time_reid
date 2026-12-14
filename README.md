# CowCrossTime-ReID

基于**耳标身份锚定**与**视觉外观特征学习**的奶牛跨时间个体重识别系统。

> **V2 现状（2026-12-10）**
> 本文下方部分章节（M0/M1、`src/cow_reid`、15 个身份）为历史记录。当前口径与入口以 [跨项目解析报告](reports/CROSS_PROJECT_ANALYSIS.md) 为准。
>
> - 身份入口：[data/identity/](data/identity/README.md)（`cow_identity.csv` / `identity_observations.csv` / `identity_relations.csv`）
> - 图库入口：[data/gallery/gallery_manifest.csv](data/gallery/gallery_manifest.csv)
> - 当前规模：46 个日期级观察、94 张可用图（A 67 + B 27）、8 个零可用、6 条跨日期关系全部 UNKNOWN
> - 阶段状态：耳标检测与审核、V2 审计与图库迁移已完成；ReID 训练暂缓
> - 脚本索引：[scripts/README.md](scripts/README.md)

## 项目目标

让计算机像人脸识别一样认识牛舍中的每一头奶牛，且身份来源可追溯：

- **阶段 A（身份登记）**：检测耳标 → OCR 读取编号 → 作为真实身份 → 跟踪牛体 → 耳标与牛体绑定 → 提取花纹特征 → 建立以 Ear ID 为键的身份库。
- **阶段 B（跨时间识别）**：新日期视频中仅凭牛体外观与花纹匹配已有身份；不可靠时输出 `Unknown`，不强行分配。

核心约束：

- Ear ID 是真实身份，Track ID 只是视频内临时编号，二者不可混用。
- 牛体轨迹由奶牛检测与跟踪独立维持，与耳标是否可见解耦。
- 宁可输出 `Unknown`，不可错认。

## 数据归属与耳标接口

耳标数据与牛体/ReID 数据分属两个项目，**耳标识别只维护一份**：

| 数据 | 唯一归属 |
|---|---|
| 耳标检测模型、OCR、候选轨迹、耳标裁剪、Ear ID 确认与审核页 | `/data1/cow_multiview_new/cow_ear_tag_detection/ear_id_candidates/` |
| 牛体检测/分割/跟踪、耳标-牛体绑定、牛体图库、ReID 特征与模型 | 本项目 |

本项目只读引用耳标身份清单：

- 配置：`configs/ear_tag_source.yaml`（已归档至 `archive/disputed_configs/`；当前入口见 `configs/core/project.yaml`）
- 接口：[src/cow_reid/identity/ear_tag_registry.py](src/cow_reid/identity/ear_tag_registry.py)（P2 从 ctreid 迁移而来）
- 交接清单：`cow_ear_tag_detection/ear_id_candidates/shared/identity_registry.csv`

只有 `identity_status=confirmed` 且 `review_status=human_confirmed` 的 9_25 编号可作为
有监督 ReID 身份锚点；9_26 的 `auto_confirmed` 仅用于查询/验证，候选编号不得自动升级。

## 当前状态

| 阶段 | 内容 | 状态 |
|---|---|---|
| M0-1 | 耳标检测器独立测试集复测 | 已完成（mAP50 0.9246 / mAP50-95 0.6492） |
| M0-2 | 奶牛检测器体检 · 标注材料准备 | 350 张预检通过，20 张试标清单已生成，等待人工试标 |
| P5 | 工程独立化收尾 | 已完成（配置、脚本、实验目录、Git 基线） |
| M1 | 9_25 单视频最小闭环 | 未开始 |

详细研究方案见 [技术实施方案](docs/技术实施方案.md)，工程约束见 [工程规范](docs/工程规范.md)。

## 文档地图

| 文档 | 类型 | 说明 |
|---|---|---|
| [README.md](README.md) | 项目入口 | 目标、安装、运行、协作 |
| [技术实施方案.md](docs/技术实施方案.md) | 技术基准（冻结） | 研究目标、技术路线、里程碑与评价指标 |
| [工程规范.md](docs/工程规范.md) | 工程规范 | 文档、数据、权重、实验与 Git 规则 |
| [ADR-0001](docs/adr/ADR-0001-项目独立化与协作架构.md) | 架构决策 | 项目独立化与协作架构的决策及后果 |
| [标注规范](data/annotations/cow_body_val/README_标注规范.md) | 使用指南 | 奶牛身体 bbox 人工标注规则 |

新增文档前先查本表，同类内容不重复创建；具体规则见 `docs/工程规范.md`。

## 目录结构

```
configs/        配置（全部使用相对路径，经统一解析）
src/cow_reid/   核心算法库（检测/跟踪/耳标/绑定/裁剪/特征/ReID/匹配/评估）
scripts/        运行入口（薄 CLI）
tests/          单元测试与结构合规测试
data/           数据（牛体图库、特征、清单、标注；耳标数据只读引用外部项目）
models/         模型权重与登记表（权重不入 Git）
experiments/    实验元数据（配置、环境、指纹、指标）
outputs/        运行产物（不入 Git，可重建）
logs/           日志（不入 Git）
docs/           设计文档与规范
reports/        阶段报告
```

## 环境要求

- Linux，Python 3.10
- CUDA 12.1 驱动；GPU 显存建议 ≥ 16 GB
- 说明：`torch==2.5.1+cu121` 支持 sm_50–sm_90，**不支持 Blackwell（sm_120）**；如需在新架构 GPU 上运行，请另建 cu128 环境

## 安装

```bash
conda create -n cow_reid python=3.10 -y
conda activate cow_reid
pip install -r requirements.txt
cp .env.example .env      # 按本机情况填写数据与视频根目录
python scripts/00_check_config.py --dataset --model configs/models/cow_det.yaml
```

## 配置

所有配置只写相对路径与 `${...}` 占位符，由 `src/cow_reid/config.py` 统一解析；没有任何脚本允许直接拼接服务器绝对路径。

| 文件 | 作用 |
|---|---|
| `configs/core/project.yaml` | 项目根推导、设备、随机种子、输出目录 |
| `configs/datasets/cows_2026.yaml` | 7 个视频的元数据与 train/val/test 划分 |
| `configs/models/cow_det.yaml` | 奶牛检测权重（相对路径 + SHA256） |
| `configs/models/eartag_det.yaml` | 耳标检测权重（相对路径 + SHA256） |
| `configs/detect_eartag.yaml` | M0-1 评测配置（迁移期，数据集由环境变量提供） |
| `configs/project.yaml` | **已废弃**，仅作历史对照，不再被读取 |

外部路径只允许通过 `.env` 提供（`.env` 不入 Git）：

| 变量 | 说明 | 是否必需 |
|---|---|---|
| `COW_VIDEO_ROOT` | 原始视频根目录 | 读视频时必需 |
| `COW_REID_DATA_ROOT` | 数据根目录，默认 `./data` | 否 |
| `COW_REID_MODEL_ROOT` | 权重根目录，默认 `./models` | 否 |
| `COW_EARTAG_DATASET_ROOT` | ear_tag_v1 数据集根目录 | 仅 M0-1 复测必需 |
| `COW_REID_DEVICE` | 默认 GPU 编号，`-1` 为 CPU | 否 |
| `COW_REID_SEED` | 随机种子，默认 42 | 否 |

## 测试

```bash
pip install -r requirements-dev.txt
PYTHONPATH=src pytest tests -q
```

`requirements.txt` 中的版本是在 2026-12-02 实测环境中锁定的。`paddlepaddle-gpu` 与 `torch` 对 CUDA 版本敏感，安装失败时请优先核对 CUDA 版本与官方索引。

## 数据与权重

- 数据、视频、权重的获取方式分别见 `data/README.md`、`models/README.md`。
- 所有权重使用 SHA256 校验；`models/registry.yaml` 记录名称、用途、来源、训练参数、指标与获取方式。
- 大规模图片与视频**不进入 Git**，仅提交清单与校验和。

## 运行

### 数据与标注流水线（01–07）

| 编号 | 脚本 | 作用 | 依赖 |
|---|---|---|---|
| 01 | `01_import_frames.py` | 历史抽帧真实复制入项目，生成清单与校验和 | 外部 frames（仅迁移时） |
| 02 | `02_archive_models.py` | 权重复制归档并生成 `models/registry.yaml` | 外部权重（仅迁移时） |
| 03 | `03_check_dataset.py` | 数据集完整性检查（只读） | 项目内数据 |
| 04 | `04_select_annotation.py` | 奶牛标注样本分层抽样 + 预览面板 | 项目内数据 + `cow_det.yaml` |
| 05 | `05_build_annotation_workspace.py` | 建立标注工作区（硬链接） | 项目内数据 |
| 06 | `06_check_annotation.py` | 标注 JSON 合规校验（只读） | 标注真值 |
| 07 | `07_audit_image_quality.py` | 图像质量审计（只读） | 项目内数据 |

常用命令：

```bash
# 配置自检
python scripts/00_check_config.py --dataset --model configs/models/cow_det.yaml

# 数据集完整性检查（逐张 SHA256 + 指纹比对）
python scripts/03_check_dataset.py

# 抽样（示例；输出目录已存在清单时会拒绝覆盖）
python scripts/04_select_annotation.py --out-dir data/annotations/cow_body_val --preview

# 标注校验
python scripts/06_check_annotation.py --scan
```

### M0 迁移期脚本

`m0_01_eartag_test_audit.py` 是 M0-1 里程碑评测入口，不属于 01–07 流水线。它依赖 `.env` 中的 `COW_EARTAG_DATASET_ROOT`（本项目的唯一可选遗留评测依赖）。

```bash
python scripts/m0_01_eartag_test_audit.py --config configs/detect_eartag.yaml
```

`m0_02_check_frames.py`、`m0_03_select_cow_annotation.py`、`m0_04_build_annotation_panel.py` 已于 P5 停止维护，保留为带提示的存根，分别由 03、04（`--preview`）取代。

### M0-2 审计集标注准备

```bash
# 350 张预检 + 生成 20 张试标清单（确定性、7 视频与 4 类场景覆盖）
python scripts/m0_05_prepare_annotation.py

# 标注工具/格式自检：合法 + 空标签 + 类别错误 + 坐标越界 + 格式错误 + 孤儿标签
python scripts/m0_06_check_yolo_labels.py --self-test

# 试标完成后做标签完整性检查
python scripts/m0_06_check_yolo_labels.py \
  --images-dir data/annotations/cow_body/v1/images \
  --labels-dir data/annotations/cow_body/v1/labels
```

标注规范见 `data/annotations/cow_body/v1/README_标注规范.md`，试标清单为 `data/annotations/cow_body/v1/pilot_20.csv`。审计集只用于评估，不进入训练集。

## 实验规范

每次实验在 `experiments/EXP-<编号>_<简述>/` 下记录，模板见 `experiments/_template/`：

- 实验编号、目的与结论
- 代码版本（commit）
- 配置快照
- 数据版本与指纹
- 权重名称与 SHA256
- Python / 关键依赖 / GPU 信息
- 运行参数
- 评估指标与产物位置

汇总表见 `experiments/registry.csv`。

## 协作规范

- 分支：`main`（稳定）、`dev`（集成）、`feat/*`、`exp/*`、`fix/*`
- 提交信息遵循 Conventional Commits：`feat: / fix: / docs: / exp: / data:`
- 实验分支只保留元数据与结论，不直接合并
- 大文件提交前会被 `.gitignore` 与文件大小检查拦截

## 数据隐私

牛舍监控数据属于生产数据，未经农场授权不得对外公开或上传公共仓库。

## 许可证

待定（团队内部使用；后续如需开源另行补充 LICENSE）。
