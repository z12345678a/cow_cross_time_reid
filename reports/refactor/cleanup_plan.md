# 清理计划（KEEP / MIGRATE / ARCHIVE / DELETE_CANDIDATE）

## 源码层

### KEEP
- src/cow_reid/ — 唯一 Config/manifest 工具入口；cow_reid.config 是统一包根

### MIGRATE
- src/ctreid/data/ear_tag_registry.py → src/cow_reid/data/identity_registry.py
- src/ctreid/reid_v2/preprocessing.py → src/cow_reid/features/preprocessing.py
- ctreid 另外 3 个小文件 → 同包内合并或删除

PRECONDITION: pytest test_reid_v2_preprocessing.py, test_config.py, test_registry.py 全绿
RISK: ctreid 的硬编码跨项目路径迁移后需通过 find_project_root 解析，否则 import 会炸

### DELETE_CANDIDATE（安全）
- src/database/, src/detection/, src/feature_extraction/, src/ocr/, src/reid/, src/segmentation/, src/tracking/ — **全部 7 个占位包**
  - 证据: source_audit 确认 0 个 top-level symbols, 0 个 scripts 导入, 0 个 tests 导入
  - DROP 安全，无代码引用
- src/evaluation/, src/gallery/, src/identity/ — 空目录，3 个

PRECONDITION: 确认 git log 里这几个目录最近一次提交在 Phase 2 之前；当前 HEAD 没有任何 import 引用它们
RISK: 无

## 模型层

### KEEP
- models/ 目录整体 + registry.yaml（SHA256 已锁）
- eartag_det_yolov8n.pt — 主线基线
- yolov8s_seg.pt — 实际在用
- reid_multiview_legacy.pth — registry 标记 legacy 禁止用，但保留作为参考

### DELETE_CANDIDATE（候选，有条件）
- models/cow_segmentation/cow_yolov8s.pt (candidate, M0-2 未验收)
- models/cow_segmentation/cow_yolov8s.onnx (candidate 导出)
- models/cow_segmentation/yolov8s_best.pt (candidate)
- models/cow_segmentation/yolov8s_best.onnx (candidate 导出)
- external/yolov8-cow-segmentation/yolov8n-seg.pt, yolov8n.pt (备选，未用)

PRECONDITION: 1) registry.yaml 已标记 status 不是 baseline；2) 所有脚本 grep 确认不 import 这些文件
RISK: 极低。模型文件在 .gitignore 中不被 git 追踪；registry.yaml 有 SHA256，删除前先在 registry 里改 status。

## 数据层

### KEEP
- data/identity/, data/gallery/, data/reid_v2/, data/manifests/ — 正式数据身份
- data/annotations/ — 审核证据

### KEEP
- data/features/ (1.5M, 320 个 .npz + features.csv) — 实际已有效：包含 9_25 索引特征和 9_25 样本级特征。后续 ReID 训练基线需读取。不要误删。

## reid_v2 manifest 断链
- data/reid_v2/manifests/*.csv 的 source_original_path 指向已删除的 data/cow_visual_gallery/
- processed images 在 data/reid_v2/images/ 下独立存在（1110 PNG），可独立使用
- 风险：**仅丢失上游溯源**，不影响数据集功能。建议在 manifest 里加一列 `note: upstream source path no longer exists; images are self-contained` 说明。

## scripts 层

### DELETE_CANDIDATE
- scripts/_execute_cleanup.py (D 类, Phase 4 清理辅助)
- scripts/_generate_cleanup_manifest.py (D 类, Phase 4 清理辅助)
- scripts/build_identity_data_index.py (36 lines, D 类, 已弃用, 旧图库已删)

PRECONDITION: grep scripts/ src/ 确认无其他脚本调用它们
RISK: 极低。文件名已 `_` 前缀或 self-mark DEPRECATED。

### KEEP（后续重命名扁平化）
- 4 个 A 类主线脚本 (build_926_confirmed_gallery, build_reid_v2_dataset, evaluate_925_expanded, evaluate_926_cross_date)
- 16 个 B 类支撑脚本
- 1 个 C 类 review_weak_ids.py（历史脚本，可评估是否保留）

## outputs 层

### FORMAL（不得归档）
- outputs/formal_update_20261210T200850/ (290M, sha256 已锁)
- outputs/stage3_seg_review/ (225M, 审核证据)

### INTERMEDIATE → 可归档
- outputs/10_cross_date_925_926/ (46M) — 评估基线可留存归档
- outputs/02_bindings/ (861M) — M0 pipeline 已归档，可清理

### EXPERIMENT → 可归档
- outputs/01_segmentation/ (5.5G) — 最大，历史探索产物

## 硬编码路径化解计划（共 26 处，分布见 script_audit.csv）
1. scripts/ 中 26 处 `/data1/...` 硬编码
   - 14 个脚本涉及（A 类 2 脚本 4 处；B 类 11 脚本 20 处；D 类 2 脚本 2 处）
   - 全部指向 `/data1/cow_multiview_new/cow_ear_tag_detection/...`（上游耳标项目）
2. ctreid/data/ear_tag_registry.py 的 2 处硬编码（同上游项目）
3. configs/core/project.yaml 增加 COW_EAR_TAG_PROJECT_ROOT=/data1/cow_multiview_new/cow_ear_tag_detection
4. 统一通过 cow_reid.config.load_config().paths.ear_tag_project_root 解析
5. 所有 data CSV 里的绝对路径（如 gallery_manifest.csv 20-28 列 9 处）→ 下次构建时改为相对路径
6. 现有 test_no_abs_paths.py 的 LEGACY_ALLOWLIST 标记了"Phase 2 再清"，现在 Phase 2 开始时一起清
