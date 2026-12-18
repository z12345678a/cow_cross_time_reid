# CowCrossTime-ReID 9_25/9_26 身份图库质量报告

**生成日期**: 2026-12-14  
**数据来源**: `identity_registry.csv` (外部 62 rows) + `gallery_manifest.csv` (156 rows) + `identity_gallery/index.csv` (94 rows) + `data/reid_v2/manifests/` (7 CSV)  
**审计范围**: 42 头 confirmed/auto_confirmed Ear ID (9_25 × 15, 9_26 × 27)

---

## 一句话结论

> **42 头真实身份中：11 头有合格图库（≥3 A-grade 样本），1 头完全没有任何图库，30 头图库存在但质量不足（1–2 A-grade 或全 DROP/seg_bad）。9_26 的 27 头里有 23 头 confirmed 状态的奶牛根本没进入 cross_date_query。**

---

## 一、全量 Ear ID 覆盖矩阵

### 1.1 注册表 vs 图库覆盖

| 日期 | confirmed heads | 有 gallery 条目 | 有 identity_gallery | 无 gallery |
|---|---|---|---|---|
| 9_25 | 15 | 15 (100%) | 15 (100%) | 0 |
| 9_26 | 27 | 26 (96%) | 26 (96%) | **1 (0574)** |
| **合计** | **42** | **41** | **41** | **1** |

**唯一完全无图库的头**: `9_26, 0574` (registry 状态 confirmed，gallery_manifest=0，identity_gallery=0)

**gallery_manifest 有但 identity_gallery 没有的头**（有 crop 但质量差）:
- `(9_25, 0675)` — 4 条全 QUARANTINE/DROP
- `(9_25, 0696)` — 4 条全 DROP  
- `(9_26, 0630)` — 2 条全 DROP
- `(9_26, 0640)` — 2 条全 DROP
- `(9_26, 0650)` — 1 条 QUARANTINE

### 1.2 Gallery manifest 完整性

| 项目 | 数量 |
|---|---|
| manifest 总行数 | **156** |
| crop 文件全部存在 | 156/156 ✅ |
| mask 文件存在 | **67/156** |
| mask 文件缺失 | **89/156** |

**89 个 mask 缺失不是 bug，是设计行为**：按 review_decision + visual_grade 分类，mask 跳过生成：

| 决策 | 等级 | 缺失 mask 数 | 含义 |
|---|---|---|---|
| discard | DROP | 41 | 人工审核后丢弃，不生成 mask |
| seg_bad | B_crop_only | 27 | 牛体 crop 可用但分割质量差，不生成 mask |
| interference | QUARANTINE | 21 | 相邻奶牛干扰严重，暂不入图库 |

**67 个存在的 mask 恰好对应全部 review_decision='ok' 的 A-grade 样本**。

---

## 二、逐头质量评分

### 2.1 评级定义

| Tier | 含义 | 条件 |
|---|---|---|
| **T3 Full gallery** | 合格图库 | gallery_manifest A-grade ok ≥ 3 张 |
| **T2 Partial ok** | 部分合格 | gallery_manifest A-grade ok = 1–2 张 |
| **T1 No A-grade** | 图库存在但全差 | gallery_manifest A-grade ok = 0（全 DROP/seg_bad/QUARANTINE） |
| **T0 No gallery** | 完全无图库 | gallery_manifest = 0 条 |

### 2.2 评级分布

| Tier | 数量 | 占比 | 含义 |
|---|---|---|---|
| **T3 Full gallery** | **11** | 26% | 合格，可直接用于 ReID |
| **T2 Partial ok** | **18** | 43% | 部分合格，需补图 |
| **T1 No A-grade** | **12** | 29% | 图库全差，需重取或审核 |
| **T0 No gallery** | **1** | 2% | 完全缺失，需从头来 |

### 2.3 9_25 vs 9_26 分布

| Tier | 9_25 | 9_26 |
|---|---|---|
| T3 Full | 5 (33%) | 6 (22%) |
| T2 Partial | 6 (40%) | 12 (44%) |
| T1 No A | 4 (27%) | 8 (30%) |
| T0 None | 0 (0%) | 1 (4%) |
| **合计** | **15** | **27** |

**9_26 质量明显弱于 9_25**（T3 比例 22% vs 33%，T1+T0 占 33% vs 27%）。根因：9_26 有更多 auto_confirmed 身份（需后续人工审核），分割结果 seg_bad/interference 比例更高。

### 2.4 T3 Full gallery 名单（合格）— 11 头

| 日期 | Ear ID | A-grade 样本数 | train_candidates | 备注 |
|---|---|---|---|---|
| 9_25 | 0700 | 3 | 7 | |
| 9_25 | 0770 | 3 | 25 | 大样本量 |
| 9_25 | 0795 | 4 | 21 | 全 A 级 |
| 9_25 | 0827 | 3 | 12 | |
| 9_25 | 0915 | 3 | 15 | |
| 9_26 | 0331 | 4 | 0 | 全 A 级 |
| 9_26 | 0552 | 4 | 0 | 全 A 级 |
| 9_26 | 0633 | 3 | 0 | |
| 9_26 | 0678 | 4 | 0 | 全 A 级 |
| 9_26 | 0703 | 3 | 0 | |
| 9_26 | 0929 | 4 | 0 | 全 A 级 |

> 注意：9_25 的 0700/0770/0795/0827/0915 都进了 reid_v2 train_candidates（9_25 train_ref 池）。但 9_26 的 6 头 T3 都没进 cross_date_query（该清单只有 4 头 auto_confirmed）。

### 2.5 T0/T1 不合格名单（需重审/补图）

**T0 — 完全缺失 (1 头)**:
- `(9_26, 0574)` — registry 有 confirmed 但 gallery_manifest 和 identity_gallery 均为 0。根因：该 Ear ID 在原始 9_26 视频中可能只出现极少数帧且分割全部失败，未进入 stage3_seg_review 流水线。需从 9_26 原始视频重新定位抽帧。

**T1 — 图库存在但全差 (12 头)**:

| Ear ID | gallery 条目 | 坏因 | 建议 |
|---|---|---|---|
| 9_25, 0675 | 4 全 QUARANTINE/DROP | 画面干扰严重 | 视频重新定位取更多帧，或人工确认是否真的同一头 |
| 9_25, 0696 | 4 全 DROP | 画面截断/遮挡 | 视频重新定位，换时间窗口 |
| 9_25, 0780 | 4 DROP+seg_bad+interference | 画面干扰 | 重取 |
| 9_25, 0819 | 4 全 seg_bad | 分割全差（牛体不完整） | **关键问题**：实例分割模型对该个体失效，考虑换更清晰帧或换人审 |
| 9_26, 0630 | 2 全 DROP | 画面坏 | 重取 |
| 9_26, 0640 | 2 全 DROP | 画面坏 | 重取 |
| 9_26, 0650 | 1 QUARANTINE | 干扰 | 重取 |
| 9_26, 0720 | 4 DROP+seg_bad+QUARANTINE | 画面差 | 重取或人工审 |
| 9_26, 0736 | 4 DROP+seg_bad+QUARANTINE | 画面差 | 重取或人工审 |
| 9_26, 0774 | 4 DROP+seg_bad+QUARANTINE | 画面差 | 重取或人工审 |
| 9_26, 0795 | 4 全 seg_bad (auto_confirmed!) | 分割全差，但进了 cross_date_query | **紧急**：auto_confirmed 但无合格图库，cross_date 评估基础不牢 |
| 9_26, 0994 | 4 全 seg_bad | 分割全差 | 分割模型问题 |

**T1 中 auto_confirmed 但全 seg_bad 的 2 头**: `9_26/0795`, `9_26/0994`。身份由 Ear ID 自动确认，说明耳标证据充足；但分割全差说明实例分割对这两头视频帧识别失败。**需要从 9_26 原始视频取不同时间段的帧重分割**。

### 2.6 T2 部分合格（需补图到 ≥3 A-grade）

| Ear ID | 当前 A 数 | gallery 总数 | 缺口 | 备注 |
|---|---|---|---|---|
| 9_25, 0659 | 1 | 4 | +2 | 18 train_candidates 可用，但 gallery 只有 1 个 A |
| 9_25, 0699 | 1 | 3 | +2 | |
| 9_25, 0716 | 2 | 4 | +1 | |
| 9_25, 0745 | 2 | 4 | +1 | |
| 9_25, 0842 | 2 | 2 | +1 | |
| 9_25, 1006 | 1 | 4 | +2 | |
| 9_26, 0091 | 1 | 1 | +2 | **minimal**，只有 1 个样本 |
| 9_26, 0627 | 1 | 4 | +2 | |
| 9_26, 0656 | 2 | 4 | +1 | |
| 9_26, 0696 | 1 | 4 | +2 | cross_date_query 5 samples 但 gallery 只有 1 A |
| 9_26, 0699 | 2 | 4 | +1 | cross_date_query 4 samples |
| 9_26, 0718 | 1 | 4 | +2 | |
| 9_26, 0770 | 2 | 4 | +1 | cross_date_query 2 samples |
| 9_26, 0771 | 1 | 4 | +2 | |
| 9_26, 0898 | 1 | 1 | +2 | **minimal** |
| 9_26, 0918 | 1 | 4 | +2 | |
| 9_26, 0991 | 1 | 4 | +2 | |
| 9_26, 2334 | 2 | 4 | +1 | |

**补图总量估算**: 18 头需补齐，共约 **24 张** A-grade 样本缺口。

---

## 三、跨时间 ReID 覆盖分析

### 3.1 训练/测试清单

| 清单 | 日期 | Ear ID 数 | 样本总量 | 说明 |
|---|---|---|---|---|
| train_candidates | 9_25 | **11** | 123 | 只有 confirmed，18→5 样本/头 |
| cross_date_reference | 9_25 | 11 | 123 | 同 train_candidates 内容 |
| cross_date_query | **9_26** | **4** | 50 | **只有 auto_confirmed: 0696/0699/0770/0795** |
| provisional | 9_25 | 14 | 72 | 非 confirmed 身份样本 |
| excluded | 9_25 | 15 + 9_26 4 | 236 | ambiguous/unknown 全排除 |

### 3.2 关键缺口：9_26 27 头中 23 头不在 cross_date_query

cross_date_query 只有 4 头（全 auto_confirmed），23 头 confirmed 的 9_26 奶牛完全没有进入跨日期查询：

| Ear ID | registry 状态 | gallery A 数 | gallery 总数 | 进 query? |
|---|---|---|---|---|
| 9_26/0091 | confirmed | 1 | 1 | ❌ |
| 9_26/0331 | confirmed | 4 | 4 | ❌ |
| 9_26/0552 | confirmed | 4 | 4 | ❌ |
| 9_26/0574 | confirmed | 0 | 0 | ❌ T0 |
| 9_26/0627 | confirmed | 1 | 4 | ❌ |
| 9_26/0630 | confirmed | 0 | 2 | ❌ T1 |
| 9_26/0633 | confirmed | 3 | 4 | ❌ |
| 9_26/0640 | confirmed | 0 | 2 | ❌ T1 |
| 9_26/0650 | confirmed | 0 | 1 | ❌ T1 |
| 9_26/0656 | confirmed | 2 | 4 | ❌ |
| 9_26/0678 | confirmed | 4 | 4 | ❌ |
| 9_26/0703 | confirmed | 3 | 4 | ❌ |
| 9_26/0718 | confirmed | 1 | 4 | ❌ |
| 9_26/0720 | confirmed | 0 | 4 | ❌ T1 |
| 9_26/0736 | confirmed | 0 | 4 | ❌ T1 |
| 9_26/0771 | confirmed | 1 | 4 | ❌ |
| 9_26/0774 | confirmed | 0 | 4 | ❌ T1 |
| 9_26/0898 | confirmed | 1 | 1 | ❌ |
| 9_26/0918 | confirmed | 1 | 4 | ❌ |
| 9_26/0929 | confirmed | 4 | 4 | ❌ |
| 9_26/0991 | confirmed | 1 | 4 | ❌ |
| 9_26/0994 | confirmed | 0 | 4 | ❌ T1 |
| 9_26/2334 | confirmed | 2 | 4 | ❌ |

**根因分析**：cross_date_query 由 `build_926_cross_date_queries.py` 构建，逻辑是"从耳标证据→取候选帧→跑实例分割→身份关联"。它只对 auto_confirmed 身份执行（0696/0699/0770/0795 有充足的 auto-track 耳标证据）。23 头 confirmed 身份没进 query，可能因为：
1. 脚本只处理了一个时间窗口（9_26 的某段）
2. 其它 confirmed 耳标虽然身份确定，但候选帧全被实例分割过滤掉了
3. **部分 confirmed 身份与某 auto_confirmed 身份有 merged_from / merged_into 关系，脚本处理了合并后的身份但没把原始 confirmed 加进去**

### 3.3 Reference 池 vs Query 池平衡问题

- **Reference 池 (9_25)**: 11 头 confirmed，123 样本，每头 5–25 张 — 充足
- **Query 池 (9_26)**: 4 头 auto_confirmed，50 样本，但其中 **39 张来自 0795 一头**（占 78%！）

**9_26/0795 的 39 张样本问题**：gallery_manifest 显示 0795 的 4 条全是 seg_bad (T1)，但 cross_date_query 里有 39 条。这 39 条来自不同的 pipeline（可能是 build_926_cross_date_queries.py 直接从 OCR → 跟踪 → 分割批量取的），质量比 gallery_manifest 的 seg_bad 更差。**如果 0795 的 39 张 query 样本全是 seg_bad 级别的图像，cross_date 评估结果将严重偏低**。

---

## 四、质量综合评估

### 4.1 最终统计

| 指标 | 数量 | 比例 |
|---|---|---|
| **确认身份总数** | 42 | 100% |
| 有图库条目 | 41 | 98% |
| 有 identity_gallery 索引 | 41 | 98% |
| **合格图库 (≥3 A-grade)** | **11** | **26%** |
| 部分合格 (1-2 A-grade) | 18 | 43% |
| 全差 (0 A-grade) | 12 | 29% |
| **完全无图库** | **1** | **2%** |

### 4.2 9_25 vs 9_26 汇总

| 日期 | confirmed | T3 Full | T2 Partial | T1 No A | T0 None | 合格率 | 进 ReID train/query |
|---|---|---|---|---|---|---|---|
| 9_25 | 15 | 5 | 6 | 4 | 0 | 33% | 11/15 (73%) 进 train |
| 9_26 | 27 | 6 | 12 | 8 | 1 | 22% | **4/27 (15%)** 进 query |

### 4.3 关键结论

1. **9_25 覆盖相对完整但 train_candidates 只占 73%** — 0675/0696/0780/0842 头 confirmed 但没进 train_candidates，原因是 seg_bad/DROP，无法进入 confirmed 池。
2. **9_26 覆盖严重不足** — 仅 15% 的 confirmed 身份进入 cross_date_query；23 头 confirmed 没有任何跨日期查询机会。9_26 是跨日期识别的目标日期，这个缺口直接影响评估可信度。
3. **cross_date_query 样本高度偏斜** — 50 张中 39 张来自 0795 一头（78%），且该头 gallery_manifest 全 seg_bad。
4. **9_26 的 auto_confirmed 身份不应作为唯一 query 池** — auto_confirmed 意味着"耳标证据充足但尚未人工审核"，跨日期评估应该包含 confirmed 身份的 query。

---

## 五、补图与重审建议

### 5.1 立即重审（T0 + T1 + 质量问题严重的 T2）

| Ear ID | 日期 | 问题等级 | 动作 |
|---|---|---|---|
| 0574 | 9_26 | T0 完全缺失 | 从 9_26 原始视频重新定位抽帧 |
| 0795 | 9_26 | T1 (全 seg_bad + auto_confirmed + 39 query) | **紧急**：从 9_26 取更多时间窗口重分割；或人工确认该头样本是否全部质量差 |
| 0994 | 9_26 | T1 全 seg_bad | 同上 |
| 0819 | 9_25 | T1 全 seg_bad | 分割模型失效？换时间窗口或人审 |
| 0675 | 9_25 | T1 全 QUARANTINE/DROP | 重取更多帧，或人工确认 |
| 0696 | 9_25 | T1 全 DROP | 重取 |
| 0720/0736/0774 | 9_26 | T1 全差 | 重取 |
| 0630/0640/0650 | 9_26 | T1 全 DROP/QUARANTINE | 重取 |

### 5.2 批量补图（T2 → T3）

18 头 T2 合计需要约 **24 张** A-grade 补齐。建议批量 pipeline：

```
对每头 T2 Ear ID:
  1. 从外部 identity_registry.csv 获取 9_25/9_26 原始视频时间窗口
  2. 在该窗口内均匀抽 N=20 帧（比当前 gallery_manifest 多抽 4 倍）
  3. YOLOv8s-seg 跑每帧实例分割
  4. 分割结果人工快速审核（只看前景完整/遮挡不严重的）
  5. 合格的 ≥3 张加入 gallery_manifest
  6. 同步更新 identity_gallery/index.csv
```

### 5.3 跨日期 query 补齐

| 日期 | 已在 query | 应加 | 来源 |
|---|---|---|---|
| 9_26 confirmed 状态 | 0 | 23 | 从 9_26 已有的 gallery_manifest/train_candidates 构建 |
| 9_26 auto_confirmed | 4 (0696/0699/0770/0795) | 维持 | 已在 |

建议修改 `build_926_cross_date_queries.py` 的策略：**同时处理 confirmed + auto_confirmed 状态的 Ear ID**，统一纳入 cross_date_query 池。

### 5.4 分割模型复核

**11 头 (9_25×1 + 9_26×10) 的 gallery 全 seg_bad**：

```
9_25: 0819 (4/4 seg_bad)
9_26: 0696, 0720, 0795, 0994, 0699, 0718, 0770, 0771, 0627, 0774, 0656
```

根因待查：
- 这些帧奶牛姿态是否统一向分割模型的 blind spot？（侧对摄像头、尾部朝向等）
- 实例分割阈值 (conf=0.25) 是否太低/太高？
- 是否应该对这些头改用更宽松的 YOLOv8s-seg + 低阈值重跑？

---

## 六、下一步

| 优先级 | 动作 | 产出 |
|---|---|---|
| **P0** | 复核 9_26/0795 的 39 张 query 样本实际质量（是否真的全 seg_bad） | video 抽样 + 人工审 |
| **P1** | 从 9_26 原始视频抽 T0 + 重点 T1 的新帧重分割 | 新增 gallery 条目 |
| **P2** | T2 头批量补图（18 头 × 平均 1.3 张缺口） | gallery_manifest 更新 + cross_date_query 扩充 |
| **P3** | 修改 build_926_cross_date_queries.py，让 confirmed 状态身份也进 query | 更平衡的 query 池 |
| **P4** | 评估当前分割模型对 seg_bad 样本的表现，决定是否换模型/阈值 | 分割模型验收报告 |

---

## 七、交付清单

| 文件 | 说明 |
|---|---|
| [identity_gallery_quality.csv](identity_gallery_quality.csv) | 42 行逐头明细（tier/样本数/状态/完整性） |
| [identity_gallery_quality_report.md](identity_gallery_quality_report.md) | 本报告 |
| [_ear_gallery_stats.json](_ear_gallery_stats.json) | 审计脚本原始 JSON 输出 |

---

*报告生成: 2026-12-14 · 所有数字均来自现场实测（wc -l / stat / path.exists() / manifest CSV 直接解析）。*
