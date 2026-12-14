# 源码审计（只读）

src/ 共 9 个顶层 Python 包，13 个顶层目录，19 个 .py 文件

## 包逐个分析

### cow_reid/ (7 files)
- 作用: Config 加载/路径解析/数据集审计/抽样/manifest 工具
- 33 top-level symbols: ConfigError, find_project_root, load_config, load_dotenv, resolve_tokens, dataset_videos, iter_splits, class Config + 15 methods
- 外部依赖: cv2, numpy, yaml, ultralytics, html, shutil
- 被 scripts 导入: **0 个**（之前是 21 个 M0 旧脚本，Phase 4 已归档）
- 被 tests 导入: test_config.py, test_registry.py
- 内部依赖: 自引用 cow_reid (循环 import 或子模块引用)
- 硬编码绝对路径: 0
- **分类**: KEEP — 冻结但仍是唯一 Config/manifest 工具入口；cow_reid.config 是 P5 设计的统一包根

### ctreid/ (5 files)
- 作用: ReID V2 预处理 + 身份注册表
- 12 top-level symbols: load_identity_registry, get_confirmed_ids, get_identity, class PreprocessConfig + load/read_mask/save_rgb/save_mask/compose_white/fit_image/prepare_ab/preprocess_paths
- 外部依赖: cv2, numpy, yaml
- 被 scripts 导入: build_926_confirmed_gallery.py, build_reid_v2_dataset.py
- 被 tests 导入: test_reid_v2_preprocessing.py
- 内部依赖: 无（不依赖其他 src 包）
- 硬编码绝对路径: 2 处（指向 /data1/cow_multiview_new/cow_ear_tag_detection/...）
- **分类**: MIGRATE → 迁入统一包 cow_reid/ 下的 data/ + features/ 子模块

### 空骨架包 (7 个, 各仅 1 个 __init__.py)
- database/, detection/, feature_extraction/, ocr/, reid/, segmentation/, tracking/
- 全部 0 个 top-level symbols, 0 个 scripts/tests 导入
- **分类**: DROP — 占位无实现，迁移 ctreid 后从统一包的子模块自然解决

### 空目录 (3 个, 无 .py)
- evaluation/, gallery/, identity/
- **分类**: ARCHIVE — Phase 2 创建后未填充；统一包下不需要

## 内部依赖图
- 跨 src 包 import: **0**（ctreid 不引用 cow_reid，反之亦然，空包也不引用任何）
- 外部依赖集中: cv2, numpy, yaml 被 cow_reid 和 ctreid 同时用；ultralytics 仅 cow_reid 用

## 结论
当前混乱来自: (1) 3 个有实质功能的包 (cow_reid+ctreid+test 遗留) + 7 个空占位；(2) ctreid 的硬编码跨项目路径需通过 configs/core/project.yaml 化解；(3) cow_reid.config 是唯一 Config 入口应作为统一包根

统一路径: 只保留 src/cow_reid/，把 ctreid.data → cow_reid.data, ctreid.reid_v2 → cow_reid.features.preprocessing。7 个空骨架删除。
