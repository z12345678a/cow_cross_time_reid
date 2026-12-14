# 配置审计

## 5 个活跃 YAML

configs/core/project.yaml  — 全局配置入口，只允许相对路径 + ${ROOT} vars
configs/datasets/cows_2026.yaml — 7 个视频元数据 + fps/resolution/split
configs/models/eartag_det.yaml — 耳标检测器参数
configs/models/cow_det.yaml — 奶牛检测器参数（候选，未验收）
configs/project.yaml — 完整目录视图，相对路径

## configs 内绝对路径扫描结果

grep -rn "/data[0-9]\+/" configs/ 返回空 — **配置层已清理干净**，无服务器硬编码路径。

scripts/ 里有 **26 处**硬编码绝对路径（见 script_audit.csv），test_no_abs_paths.py 用 LEGACY_ALLOWLIST 显式放行。

## configs/core/project.yaml vs configs/project.yaml — DIFF 不是简单重复

真实 diff 内容（硬证据）：

| 维度 | core/project.yaml | project.yaml |
|---|---|---|
| 路径风格 | `${PROJECT_ROOT}/outputs/...` | `outputs/...` 相对路径 |
| 多环境 | `${DATA_ROOT}` `${MODEL_ROOT}` `${ENV:COW_REID_SEED:42}` | 无 `${ENV:...}` 占位 |
| 额外字段 | `seed`, `gpu`, `compliance_check` | `scripts`, `docs`, `src`, `archive` 目录 |
| cow_visual_gallery | `${DATA_ROOT}/cow_visual_gallery`（已不存在） | 同 |

**核心分歧**：core 是"运行时加载的配置引擎"（支持多环境变量、有合规检查开关）；project.yaml 是"人类可读的目录地图"。两者**不是重复**，而是互补。建议 Phase 2 合并为单一文件，既保留 `${ROOT}` 变量又包含所有目录路径定义。

## 参数已失效

- configs/models/cow_det.yaml 的 weights 指向 models/cow_segmentation/ — 路径正确
- configs/models/cow_det.yaml 若仍标记 status: baseline — 应改为 candidate（M0-2 未验收）

## 模型注册缺口

**registry.yaml 只覆盖 models/ 目录**，但 `external/yolov8s-seg.pt`（23M）是主线分割模型（build_926_confirmed_gallery.py 实际调用），它**没有登记 SHA256**。registry.yaml 目前只登记：eartag_det_yolov8n, cow_det_yolov8s, reid_multiview_legacy 三个。

验证：`sha256sum external/yolov8s-seg.pt` = `0bac0770b55e5eb5b76a61bc535673288dcec36c2bc0cd25ee0d584c632f3413` — 这个值不存在于 registry.yaml 中。

同理 external/yolov8-cow-segmentation/ 下 3 个权重也都没登记。

**建议**：registry.yaml 的 path_base 扩展为同时覆盖 `models/` 和 `external/`，或者在 registry.yaml 里显式登记所有主线使用的权重。

## SHA256 抽样验证结果

| 模型 | registry SHA256 | 实际 sha256sum | 匹配 |
|---|---|---|---|
| eartag_yolov8n.pt | bee7f8eb... | bee7f8eb... | ✅ |
| yolov8s-seg.pt | (未登记) | 0bac0770... | — |

eartag 模型 baseline 地位可靠，SHA256 自复制以来未变。

## 硬编码路径化解方案（Phase 2）

当前 scripts/ 26 处 + ctreid/ 2 处 = **28 处**硬编码 `/data1/cow_multiview_new/cow_ear_tag_detection/...`：
1. configs/core/project.yaml 增加 `paths.ear_tag_project_root: ${ENV:COW_EAR_TAG_PROJECT_ROOT:/data1/cow_multiview_new/cow_ear_tag_detection}`
2. scripts 统一通过 `cow_reid.config.load_config().paths.ear_tag_project_root` 解析
3. ctreid/data/ear_tag_registry.py 的 `_DEFAULT_REGISTRY` → `load_config()` 获取
4. data CSV 里的绝对路径（gallery_manifest.csv 20-28 列共 9 处）→ 下次构建时改为相对路径
5. 现有 test_no_abs_paths.py 的 LEGACY_ALLOWLIST 在 Phase 2 全部清完后清空
