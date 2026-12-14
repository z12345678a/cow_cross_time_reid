# models/ —— 权重目录说明

权重文件**不进入 Git**；所有模型必须在 `models/registry.yaml` 登记名称、用途、状态、SHA256、来源、训练参数与指标。

## 当前登记

| 名称 | 用途 | 状态 | 文件 |
|---|---|---|---|
| `eartag_det_yolov8n` | 耳标检测（身份登记入口） | baseline | `ear_tag/eartag_yolov8n.pt` |
| `cow_det_yolov8s` | 奶牛身体检测 | candidate | `cow_segmentation/cow_yolov8s.pt` |
| `reid_multiview_legacy` | 历史多视角 ReID | legacy_reference（禁止使用） | `reid/reid_multiview_legacy.pth` |

模型配置与注册表一一对应：

- `configs/models/eartag_det.yaml`
- `configs/models/cow_det.yaml`

## 校验

```bash
python scripts/00_check_env.py
```

会校验每个权重的文件大小与 SHA256，并与注册表逐项比对；不一致直接报错。

## 规则

- 权重只读，复制归档后不覆盖；再训练产物写入 `outputs/06_models/` 并另行登记。
- 不按文件名取权重，一律通过配置 + 注册表 + SHA256 定位。
- 来源路径只作为溯源信息记录在 `registry.yaml` 的 `source.origin_path`，运行时不得依赖旧项目路径。
- 新增权重必须先登记指纹，再提交配置。
