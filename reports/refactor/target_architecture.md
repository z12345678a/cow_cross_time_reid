## 目标架构

### 目录设计

cow_cross_time_reid/
├── configs/
│   └── project.yaml           ← 合并 core/project.yaml + project.yaml
│   └── datasets/
│   └── models/
├── src/
│   └── cow_reid/              ← 唯一正式 Python 包
│       ├── __init__.py
│       ├── config/            ← 现有 cow_reid/config.py + dotenv
│       ├── data/              ← 迁移 ctreid/data/ear_tag_registry.py
│       ├── detection/         ← 耳标检测入口 (ultralytics YOLOv8n)
│       ├── ocr/               ← PaddleOCR 封装
│       ├── segmentation/      ← YOLOv8s-seg 封装
│       ├── tracking/          ← ByteTrack / BoT-SORT 封装
│       ├── identity/          ← identity_registry.csv + gallery manifest 读取
│       ├── features/          ← 迁移 ctreid/reid_v2/preprocessing.py + 未来特征提取
│       ├── retrieval/         ← ReID 相似度匹配
│       ├── evaluation/        ← 跨日期查询评估
│       ├── visualization/     ← HTML 报告生成
│       └── utils/             ← SHA256, logging, path 工具
├── scripts/                   ← 扁平化的 P1-P6 入口脚本
│   ├── register_identity.py        ← P1 入口
│   ├── build_gallery.py            ← P3+P4 入口
│   ├── train_reid.py               ← P5 入口
│   ├── evaluate_reid.py            ← P6 入口
│   └── run_inference.py            ← 最终推理入口
├── data/
│   ├── identity/              ← 保留
│   ├── gallery/               ← 保留
│   ├── datasets/              ← reid_v2 迁移进来
│   └── manifests/             ← 保留
├── models/                    ← 保留 + registry.yaml
├── experiments/               ← 保留
├── outputs/                   ← 保留 + formal_update_ 移出
├── reports/
├── tests/
├── docs/
├── pyproject.toml             ← 需新建
├── LICENSE                    ← 需新建
└── README.md

### 迁移路线（三轮）

**Round 1 — 源码合并**
1. ctreid/data/ear_tag_registry.py → cow_reid/data/identity_registry.py （改名更清晰）
2. ctreid/reid_v2/preprocessing.py → cow_reid/features/preprocessing.py
3. 所有 import from ctreid.* → from cow_reid.data.* / from cow_reid.features.*
4. 删除 7 个空骨架包
5. pytest 全绿

**Round 2 — 配置统一**
1. 合并 configs/core/project.yaml + configs/project.yaml
2. 所有 scripts 的硬编码跨项目路径 → find_project_root 解析
3. ctreid 的 _DEFAULT_REGISTRY → load_config() 获取

**Round 3 — 数据规范化**
1. data/reid_v2 → data/datasets/reid_v2 (冻结版本)
2. gallery_manifest + identity_gallery 合并为统一 gallery/index.csv
3. scripts/ 扁平化入口命名（register_identity, build_gallery, train_reid, evaluate_reid）
