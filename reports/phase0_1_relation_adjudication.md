# Phase 0.1 跨日期身份关系裁定

生成时间：2026-12-14T23:21:47+08:00
范围：9_25 ↔ 9_26 的 4 条同编号关系、2 条悬空关系，以及由修正记录推导的 2 条候选关系。
原则：只整理证据，不修改 `identity_relations.csv`；未由人工在对照页签字前，不把任何关系升格为 CONFIRMED_SAME。

## 一、裁定汇总

| 裁定状态 | 数量 |
|---|---:|
| CONFIRMED_SAME | 0 |
| CONFIRMED_DIFFERENT | 0 |
| UNRESOLVED | 8 |

其中：官方同编号关系 4 条；悬空关系 2 条；修正后候选关系 2 条。
**当前可靠跨日期身份交集：0。**

## 二、逐条结论

| relation | 类型 | 状态 | 建议 | 耳标证据 | 牛体样本 | HSV corr |
|---|---|---|---|---|---:|
| REL_2025-09-25_0696_2025-09-26_0696 | official | UNRESOLVED | LIKELY_SAME_TAG_ONLY | 0696(9_25) vs 0696(9_26) | 0+3 | 0.0 |
| REL_2025-09-25_0699_2025-09-26_0699 | official | UNRESOLVED | LIKELY_SAME | 0699(9_25) vs 0699(9_26) | 1+3 | 0.7533 |
| REL_2025-09-25_0770_2025-09-26_0770 | official | UNRESOLVED | LIKELY_SAME | 0770(9_25) vs 0770(9_26) | 3+4 | 0.7077 |
| REL_2025-09-25_0795_2025-09-26_0795 | official | UNRESOLVED | NEEDS_PATTERN_REVIEW | 0795(9_25) vs 0795(9_26) | 4+2 | 0.2287 |
| CONFLICT_2025-09-25_0627_2025-09-26_0627 | dangling | UNRESOLVED | INVALID_RELATION_REBUILD | 0627(9_25) vs 0627(9_26) | 0+3 | 0.0 |
| CONFLICT_2025-09-25_0678_2025-09-26_0678 | dangling | UNRESOLVED | INVALID_RELATION_REBUILD | 0678(9_25) vs 0678(9_26) | 0+4 | 0.0 |
| CAND_2025-09-25_0827_2025-09-26_0627 | candidate | UNRESOLVED | NEEDS_REVIEW | 0827(9_25) vs 0627(9_26) | 4+3 | 0.4439 |
| CAND_2025-09-25_0675_2025-09-26_0678 | candidate | UNRESOLVED | NEEDS_REVIEW | 0675(9_25) vs 0678(9_26) | 0+4 | 0.0 |

## 三、逐条证据

### REL_2025-09-25_0696_2025-09-26_0696

- 类型：official；原状态：UNKNOWN / pending_cross_date_verification
- 裁定：**UNRESOLVED**；建议：**LIKELY_SAME_TAG_ONLY**
- 理由：两日期均为人工确认的同编号身份，耳标投票一致；但至少一侧没有有效牛体样本，无法做花纹比对，不能据此升格为 CONFIRMED_SAME。
- 9_25 侧（0696）：primary=0696 tracks=2 frames=10 4digit=6 votes=0696:5; 1825:1 conflict=False
  - observation：2025-09-25_0696；审核：confirmed；来源：ear_tag_review_2025-12-10
  - 有效牛体样本：0（A=0，B=0）；tracks：无
  - 证据：`/data1/cow_multiview_new/cow_ear_tag_detection/ear_id_candidates/9_25/0696` 
- 9_26 侧（0696）：primary=0696 tracks=5 frames=25 4digit=21 votes=0696:17; 1529:1; 5006:1 conflict=False
  - observation：2025-09-26_0696；审核：confirmed；来源：ear_tag_review_2025-12-10
  - 有效牛体样本：3（A=1，B=2）；tracks：313, 317
  - 证据：`/data1/cow_multiview_new/cow_ear_tag_detection/ear_id_candidates/9_26/0696`
- 外观辅助：HSV corr=0.0，dHash 距离=99，最佳对 无可用牛体 crop
- 审核人：待人工填写

### REL_2025-09-25_0699_2025-09-26_0699

- 类型：official；原状态：UNKNOWN / pending_cross_date_verification
- 裁定：**UNRESOLVED**；建议：**LIKELY_SAME**
- 理由：同编号且两日期人工确认；耳标投票一致；中心区域 HSV 直方图相关 0.7533（辅助指标，非生物特征鉴定）。仍需人工在对照页确认花纹。
- 9_25 侧（0699）：primary=0699 tracks=2 frames=49 4digit=31 votes=0699:29; 0609:2 conflict=False
  - observation：2025-09-25_0699；审核：confirmed；来源：ear_tag_review_2025-12-10
  - 有效牛体样本：1（A=1，B=0）；tracks：1021
  - 证据：`/data1/cow_multiview_new/cow_ear_tag_detection/ear_id_candidates/9_25/0699` 
- 9_26 侧（0699）：registration decision=confirmed tracks=6 consistent=6 4digit=14 vote_share=1.0 dist={"0699": 14}
  - observation：2025-09-26_0699；审核：confirmed；来源：ear_tag_review_2025-12-10
  - 有效牛体样本：3（A=2，B=1）；tracks：937, 992
  - 证据：`/data1/cow_multiview_new/cow_ear_tag_detection/ear_id_candidates/9_26/identity_registration`
- 外观辅助：HSV corr=0.7533，dHash 距离=30，最佳对 9_25_0699_t01021_f0040390 ↔ 9_26_0699_t00992_f0060000
- 审核人：待人工填写

### REL_2025-09-25_0770_2025-09-26_0770

- 类型：official；原状态：UNKNOWN / pending_cross_date_verification
- 裁定：**UNRESOLVED**；建议：**LIKELY_SAME**
- 理由：同编号且两日期人工确认；耳标投票一致；中心区域 HSV 直方图相关 0.7077（辅助指标，非生物特征鉴定）。仍需人工在对照页确认花纹。
- 9_25 侧（0770）：primary=0770 tracks=22 frames=350 4digit=288 votes=0770:284; 1770:3; 1925:1 conflict=False
  - observation：2025-09-25_0770；审核：confirmed；来源：ear_tag_review_2025-12-10
  - 有效牛体样本：3（A=3，B=0）；tracks：202, 3, 78
  - 证据：`/data1/cow_multiview_new/cow_ear_tag_detection/ear_id_candidates/9_25/0770` 
- 9_26 侧（0770）：primary=0770 tracks=7 frames=51 4digit=19 votes=0770:13; 8870:1; 0270:1 conflict=False
  - observation：2025-09-26_0770；审核：confirmed；来源：ear_tag_review_2025-12-10
  - 有效牛体样本：4（A=2，B=2）；tracks：836, 878, 894
  - 证据：`/data1/cow_multiview_new/cow_ear_tag_detection/ear_id_candidates/9_26/0770`
- 外观辅助：HSV corr=0.7077，dHash 距离=35，最佳对 9_25_0770_t00003_f0000110 ↔ 9_26_0770_t00894_f0054630
- 审核人：待人工填写

### REL_2025-09-25_0795_2025-09-26_0795

- 类型：official；原状态：UNKNOWN / pending_cross_date_verification
- 裁定：**UNRESOLVED**；建议：**NEEDS_PATTERN_REVIEW**
- 理由：同编号且人工确认，但外观辅助相似度偏低（HSV corr=0.2287），需人工重点检查是否为同号不同牛。
- 9_25 侧（0795）：primary=0795 tracks=10 frames=101 4digit=93 votes=0795:91; 0725:1; 0790:1 conflict=False
  - observation：2025-09-25_0795；审核：confirmed；来源：ear_tag_review_2025-12-10
  - 有效牛体样本：4（A=4，B=0）；tracks：949, 961, 966
  - 证据：`/data1/cow_multiview_new/cow_ear_tag_detection/ear_id_candidates/9_25/0795` 
- 9_26 侧（0795）：primary=0795 tracks=22 frames=206 4digit=157 votes=0795:152; 1795:1; 0105:1 conflict=False
  - observation：2025-09-26_0795；审核：confirmed；来源：ear_tag_review_2025-12-10
  - 有效牛体样本：2（A=0，B=2）；tracks：138
  - 证据：`/data1/cow_multiview_new/cow_ear_tag_detection/ear_id_candidates/9_26/0795`
- 外观辅助：HSV corr=0.2287，dHash 距离=28，最佳对 9_25_0795_t00949_f0038980 ↔ 9_26_0795_t00138_f0009280
- 审核人：待人工填写

### CONFLICT_2025-09-25_0627_2025-09-26_0627

- 类型：dangling；原状态：UNKNOWN / needs_patterning_verification
- 裁定：**UNRESOLVED**；建议：**INVALID_RELATION_REBUILD**
- 理由：一侧 observation 不存在（原始 9_25 记录已被修正为其它编号），该关系无法成立；建议按修正后编号重建关系，不要直接改为 SAME/DIFFERENT。
- 9_25 侧（0627）：无耳标汇总证据
  - observation：2025-09-25_0627；审核：无；来源：无
  - 有效牛体样本：0（A=0，B=0）；tracks：无
  - 证据：`` 该 observation 不存在（悬空引用）
- 9_26 侧（0627）：primary=0627 tracks=8 frames=45 4digit=27 votes=0627:26; 1627:1 conflict=False
  - observation：2025-09-26_0627；审核：confirmed；来源：ear_tag_review_2025-12-10
  - 有效牛体样本：3（A=1，B=2）；tracks：820, 824, 829
  - 证据：`/data1/cow_multiview_new/cow_ear_tag_detection/ear_id_candidates/9_26/0627`
- 外观辅助：HSV corr=0.0，dHash 距离=99，最佳对 无可用牛体 crop
- 审核人：待人工填写

### CONFLICT_2025-09-25_0678_2025-09-26_0678

- 类型：dangling；原状态：UNKNOWN / needs_patterning_verification
- 裁定：**UNRESOLVED**；建议：**INVALID_RELATION_REBUILD**
- 理由：一侧 observation 不存在（原始 9_25 记录已被修正为其它编号），该关系无法成立；建议按修正后编号重建关系，不要直接改为 SAME/DIFFERENT。
- 9_25 侧（0678）：无耳标汇总证据
  - observation：2025-09-25_0678；审核：无；来源：无
  - 有效牛体样本：0（A=0，B=0）；tracks：无
  - 证据：`` 该 observation 不存在（悬空引用）
- 9_26 侧（0678）：primary=0678 tracks=10 frames=124 4digit=89 votes=0678:84; 0670:4; 0676:1 conflict=False
  - observation：2025-09-26_0678；审核：confirmed；来源：ear_tag_review_2025-12-10
  - 有效牛体样本：4（A=4，B=0）；tracks：1021, 1154, 1155, 1164
  - 证据：`/data1/cow_multiview_new/cow_ear_tag_detection/ear_id_candidates/9_26/0678`
- 外观辅助：HSV corr=0.0，dHash 距离=99，最佳对 无可用牛体 crop
- 审核人：待人工填写

### CAND_2025-09-25_0827_2025-09-26_0627

- 类型：candidate；原状态：CANDIDATE / not_in_truth_table
- 裁定：**UNRESOLVED**；建议：**NEEDS_REVIEW**
- 理由：由原始修正记录推导出的候选配对，尚未进入 identity_relations；耳标编号不同，需人工结合花纹确认。
- 9_25 侧（0827）：primary=0827 tracks=7 frames=29 4digit=24 votes=0827:21; 0327:2; 0027:1 conflict=False
  - observation：2025-09-25_0827；审核：confirmed；来源：ear_tag_review_2025-12-10
  - 有效牛体样本：4（A=3，B=1）；tracks：682, 926, 929
  - 证据：`/data1/cow_multiview_new/cow_ear_tag_detection/ear_id_candidates/9_25/0827` 
- 9_26 侧（0627）：primary=0627 tracks=8 frames=45 4digit=27 votes=0627:26; 1627:1 conflict=False
  - observation：2025-09-26_0627；审核：confirmed；来源：ear_tag_review_2025-12-10
  - 有效牛体样本：3（A=1，B=2）；tracks：820, 824, 829
  - 证据：`/data1/cow_multiview_new/cow_ear_tag_detection/ear_id_candidates/9_26/0627`
- 外观辅助：HSV corr=0.4439，dHash 距离=33，最佳对 9_25_0827_t00682_f0032460 ↔ 9_26_0627_t00820_f0051610
- 审核人：待人工填写

### CAND_2025-09-25_0675_2025-09-26_0678

- 类型：candidate；原状态：CANDIDATE / not_in_truth_table
- 裁定：**UNRESOLVED**；建议：**NEEDS_REVIEW**
- 理由：由原始修正记录推导出的候选配对，尚未进入 identity_relations；耳标编号不同，需人工结合花纹确认。
- 9_25 侧（0675）：primary=0675 tracks=5 frames=71 4digit=51 votes=0675:50; 1675:1 conflict=False
  - observation：2025-09-25_0675；审核：confirmed；来源：ear_tag_review_2025-12-10
  - 有效牛体样本：0（A=0，B=0）；tracks：无
  - 证据：`/data1/cow_multiview_new/cow_ear_tag_detection/ear_id_candidates/9_25/0675` 
- 9_26 侧（0678）：primary=0678 tracks=10 frames=124 4digit=89 votes=0678:84; 0670:4; 0676:1 conflict=False
  - observation：2025-09-26_0678；审核：confirmed；来源：ear_tag_review_2025-12-10
  - 有效牛体样本：4（A=4，B=0）；tracks：1021, 1154, 1155, 1164
  - 证据：`/data1/cow_multiview_new/cow_ear_tag_detection/ear_id_candidates/9_26/0678`
- 外观辅助：HSV corr=0.0，dHash 距离=99，最佳对 无可用牛体 crop
- 审核人：待人工填写

## 四、关联冲突核查

- `0700`：仅 9_25 有身份与样本，9_26 无记录，不构成跨日期关系；与 0795 在同一帧（38970）出现，属两条不同轨迹、同帧多牛，不是重复绑定。
- `0675`：9_25 确认 0675，但 4 条样本全部被剔除，无有效牛体图；9_26 存在独立 0678（84 票），二者编号不同。原始 9_25 已把 0678 修正为 0675，因此真正需要核对的是 `CAND_2025-09-25_0675_2025-09-26_0678`，当前无外观证据，保持 UNRESOLVED。
- `9_26/0699`：observation 的 `evidence_path` 指向不存在的 `ear_id_candidates/9_26/0699/`，实际证据保存在 `ear_id_candidates/9_26/identity_registration/`（14 帧 4 位、6/6 track 一致、vote_share=1.0）。这是路径字段不一致，不是身份冲突。
- `9_26/0795`：审核时备选号含 0735，但主投票 0795 占 152/157；0735 在 9_26 是独立身份。需在花纹对照页确认 0795 未被 0735 混淆。

## 五、可追溯性

- 每条关系的耳标证据路径、observation、track、样本 image_id 均写入 `phase0_1_relation_adjudication.csv`。
- 对照页：`phase0_1_visual_review.html`。
- 本阶段未修改 `identity_relations.csv`、`identity_observations.csv` 和图库。
