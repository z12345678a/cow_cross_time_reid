# 身份图库重组完整性校验（第一轮，只读）

## 计数核对

| 项 | 预期 | 实际 | 结果 |
|---|---:|---:|---|
| 合格样本（index 行） | 94 | 94 | PASS |
| 其中 A 级（crop+mask 链接） | 67 | 67 | PASS |
| 其中 B 级（仅 crop 链接，无 Mask） | 27 | 27 | PASS |
| 有效 Mask 链接 | 67 | 67 | PASS |
| 剔除样本（excluded 索引） | 62 | 62 | PASS |
| 剔除样本 crop 可追溯 | 62 | 62 | PASS |
| 目标 crop 路径冲突 | 0 | 0 | PASS |
| 目标软链解析失败 | 0 | 0 | PASS |
| 身份目录数（含无样本） | 42 | 42 | PASS |

## 逐项验收

1. 94 张合格样本全部有明确目标位置：PASS
2. 67 个 Mask 全部有明确目标位置：PASS
3. 27 张 B 级不生成 Mask 链接：PASS
4. 62 条剔除样本可追溯：PASS
5. 未确认任何跨日期身份：PASS（仅按编号归集，manifest 保留 observation_id）
6. 未修改任何原始数据：PASS（本脚本只写 reports/identity_gallery_reorganization_preview/）

## 目标结构说明

- 每 Ear ID 一目录，内部 `crops/<date_label>/`、`masks/<date_label>/`，只放相对软链。
- A 级：crop + mask；B 级：crop only；无合格样本：只保留 `manifest.csv`。
- 跨日期同号不合并：同一 Ear ID 下按 `9_25`、`9_26` 日期分层，`observation_id` 逐条保留。
