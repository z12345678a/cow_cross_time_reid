# data/identity 身份数据说明

> 版本：V2.0 / 2026-12-10
> 本目录是系统的**唯一身份读取入口**。所有运行时逻辑只读这里，不再直接读旧 registry。

## 三张表

| 文件 | 行数 | 含义 |
|---|---:|---|
| `cow_identity.csv` | 42 | **身份档案占位表**：记录出现过的 42 个 ear_id，`cow_id` 全部留空，**不代表已经确认 42 头全局奶牛** |
| `identity_observations.csv` | 46 | 日期级身份观察，一个 `observation_id` = 一个日期 + 一个 ear_id |
| `identity_relations.csv` | 6 | 跨日期关系，`relation_type` 全部为 `UNKNOWN` |

## 身份权威链

1. **人工审核 decisions**（耳标项目 `identity_review/decisions/`）：唯一可直接决定身份的证据。
2. **本目录三张表 + `data/gallery/gallery_manifest.csv`**：系统运行时唯一读取入口。
3. **旧 `identity_registry.csv`**：仅历史参考，不能覆盖新审核结论；不一致时以 decisions 为准。
4. **OCR 原始读数 / Track ID**：只是候选线索，不构成身份。

## cow_id 为什么为空

- 跨日期同号（0696/0699/0770/0795）没有做花纹比对，不能证明是同一头牛。
- 编号碰撞（0627/0678）已显式写入 `identity_relations.csv`，状态为 UNKNOWN。
- 只有经过人工确认或充分证据验证后，才能分配同一个 `cow_id`。

## observation_id 规则

```
2025-09-25_0770
└────┬───┘ └┬─┘
   日期     ear_id
```

- 同一 ear_id 在不同日期生成不同 observation_id。
- Track ID 不进入 observation_id，也不作为身份目录。

## 不要做的事

- 不要根据耳标编号自动合并跨日期 observation。
- 不要用相似度单独把 relation 改成 SAME_COW。
- 不要覆盖旧版本表；补采/补审后应生成新版本并记录哈希。

## 相关文件

- 图库清单：`../gallery/gallery_manifest.csv`
- 迁移报告：`../../reports/v2_migration_report.md`
- 跨项目解析报告：`../../reports/CROSS_PROJECT_ANALYSIS.md`
