# data/ —— 数据目录说明

牛舍监控属于生产数据，未经农场授权不得对外公开或上传公共仓库。图片、视频等大文件**不进入 Git**，仅提交清单、校验和与标注真值。

## 目录结构

```
data/
├── images/          # 4898 张抽帧，按视频分目录（不入 Git）
├── raw/             # 原始视频软链接占位（视频不入 Git）
├── manifests/       # 清单、校验和、数据集注册表（入 Git）
│   ├── images_manifest.csv
│   ├── frames_audit.csv / .json
│   ├── dataset_registry.yaml
│   └── checksums/images_sha256.txt
└── annotations/
    ├── cow_body/v1/         # 正式标注工作区（images 为硬链接，label 入 Git）
    └── cow_body_val/        # M0-2 历史标注材料（只读保留）
```

## 数据集 cows_2026 v1

| 项 | 值 |
|---|---|
| 图片数 | 4898 |
| 分辨率 / 帧率 | 2560×1440 / 25 FPS |
| 划分 | train：9_25–9_28；val：9_29；test：11_2–11_3 |
| 划分规则 | 按视频日期划分，禁止帧级随机划分 |
| 指纹 | 见 `data/manifests/dataset_registry.yaml` 的 `fingerprint_sha256` |

图片是最初从历史抽帧目录**真实复制**（`shutil.copy2`）到项目内的，复制前后逐张 SHA256 校验；当前 `data/images` 不依赖任何外部项目。

## 使用方式

- 完整性检查：`python scripts/03_check_dataset.py`
- 重建清单（仅迁移期）：`python scripts/01_import_frames.py --source-frames <历史抽帧根目录>`
- 原始视频路径通过 `.env` 的 `COW_VIDEO_ROOT` 提供，不写入配置文件。

## 标注

- 标注规范见 `data/annotations/cow_body/v1/README_标注规范.md`（单类别 `cow`）。
- 第一批试标清单为 `data/annotations/cow_body/v1/pilot_20.csv`（20 张，覆盖 7 个视频与 4 类场景）。
- 标注结果为 YOLO txt，用 `scripts/m0_06_check_yolo_labels.py` 校验。
- 审计集只用于评估奶牛检测器，不进入训练集。
