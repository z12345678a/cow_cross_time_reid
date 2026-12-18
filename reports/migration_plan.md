# 迁移方案（旧路径 → 新路径）

> 对象：`/data1/cow_multiview_new/cow_cross_time_reid/`
> 状态：**本文件仅为方案，未执行任何移动/删除/重命名/覆盖**。
> 依据：[project_file_audit.md](project_file_audit.md)（问题清单）、[proposed_directory_structure.md](proposed_directory_structure.md)（目标结构）、[file_inventory.csv](file_inventory.csv)（逐文件清单）

---

## 0. 安全红线（整个迁移期间必须遵守）

1. **先备份、后动手**：任何移动前先 `sha256` 快照 + `tar` 备份清单（只备份清单与关键表，不复制大目录）。
2. **只 dry-run，不直接执行**：所有批量动作先 `rsync -avn` / `mv -n` 预演，输出清单经人工确认。
3. **不删除、不覆盖**：需要"去重"时只做 `硬链接替换` 或"移动到 archive"，禁止 `rm`。
4. **一次只动一个阶段**，每阶段结束跑完整校验，通过后再进入下一阶段。
5. **冻结实验与人工审核记录永不移动**：`outputs/09_reid_baseline/`、`outputs/10_cross_date_925_926/`、`outputs/stage3_seg_review/decisions/`、`data/gallery/`、`data/identity/`、`backups/`。
6. **跨项目目录只读**：`cow_ear_tag_detection/`、`cow_multiview_new/models/`、`raw_videos/` 一律不改。
7. **每阶段留档**：记录 `before/after` 文件数与 SHA256 汇总，写到 `reports/migration_log_<阶段>.md`。

---

## 1. 阶段划分（建议顺序）

| 阶段 | 主题 | 是否可跳过 | 风险 |
|---|---|---|---|
| 0 | 冻结快照与基线校验 | 不可 | 无 |
| 1 | 修复 P0（代码包恢复、manifest 溯源、断链） | 不可 | 低（只增不改数据） |
| 2 | 临时/测试产物隔离到 `outputs/_scratch/` | 可 | 低 |
| 3 | 重复副本收敛（硬链接或归档） | 可延后 | 中（需确认引用） |
| 4 | 目录归位（方案 A：A1–A6） | 可延后 | 中（脚本路径） |
| 5 | 脚本分区 + 路径相对化 | 可延后 | 中 |
| 6 | 全链路复现验证 | 不可 | 低 |

---

## 2. 阶段 0：冻结快照（只读）

```bash
cd /data1/cow_multiview_new/cow_cross_time_reid

# 0.1 记录当前状态（不修改任何文件）
find . -path ./.git -prune -o -type f -printf '%s\t%p\n' | sort -k2 > /tmp/snapshot_files_before.txt
du -sh data outputs archive models > /tmp/snapshot_sizes_before.txt

# 0.2 关键表单独快照（身份链 + 图库 + 冻结实验元数据）
sha256sum data/identity/*.csv data/gallery/gallery_manifest.csv \
          data/identity_gallery/index.csv data/reid_v2/manifests/*.csv \
          outputs/09_reid_baseline/*.csv outputs/10_cross_date_925_926/*.csv \
          > reports/migration_checksums_before.txt

# 0.3 git 基线
git status --short > /tmp/git_status_before.txt
git rev-parse HEAD > /tmp/git_head.txt
```

验收标准：`migration_checksums_before.txt` 全部可解析；`git_head.txt` 非空。

---

## 3. 阶段 1：修复 P0

### 1.1 恢复 `cow_reid` 包（可从 git 恢复，零风险）

```bash
# 先看会恢复哪些文件（只读）
git status --short src/
git ls-tree -r --name-only HEAD src/

# 执行（会恢复 7 个已删除文件）
git checkout -- src/cow_reid

# 校验
python -c "import sys; sys.path.insert(0,'src'); import cow_reid; print('ok')"   # 用项目 conda 环境
```

影响：恢复 `src/cow_reid/{__init__.py,config.py,datasets/{__init__,audit,selection}.py,io/{__init__,manifest}.py}`，使 `scripts/00_*`、`01_*`–`05_*`、`m0_01/m0_05–m0_19`、`tests/test_config.py`、`tests/test_registry.py`、`tests/test_yolo_labels.py` 恢复可导入。
回滚：`git rm -r --cached src/cow_reid && rm -rf src/cow_reid`（或在备份分支上还原）。

### 1.2 重建 `ctreid` 包（git 无记录，必须新建）

需要恢复的最小能力（按调用点）：

| 调用点 | 需要提供的符号 |
|---|---|
| `scripts/build_reid_v2_dataset.py:37` | `ctreid.data.ear_tag_registry.get_identity`、`load_identity_registry` |
| `scripts/build_reid_v2_dataset.py:38` | `ctreid.reid_v2.preprocessing.*`（A/B 预处理、256 尺寸、mean/std、白底合成） |
| `scripts/build_926_confirmed_gallery.py` | 同上（按实际 import 补） |
| `tests/test_reid_v2_preprocessing.py:16` | 预处理函数的单元测试契约 |

建议落点（与 `data/reid_v2/README.md` 描述一致）：

```
src/ctreid/
├── __init__.py
├── data/
│   ├── __init__.py
│   └── ear_tag_registry.py      # 只读加载 identity_registry.csv
└── reid_v2/
    ├── __init__.py
    └── preprocessing.py         # 按 data/reid_v2/configs/preprocessing.yaml 实现
```

验收：`pytest tests/test_reid_v2_preprocessing.py -q` 通过；`python scripts/build_reid_v2_dataset.py --help` 不报 ImportError。
回滚：新文件，删除即可（不影响数据）。

### 1.3 修复 `data/reid_v2` 溯源断链（只改 manifest 列，不改行数）

问题：`source_original_path`/`source_mask_path`/`source_masked_path` 共 1,227 个单元格指向已删除的 `data/cow_visual_gallery/`。

建议做法（按优先级）：

| 方案 | 做法 | 优点 | 缺点 |
|---|---|---|---|
| 1（推荐） | 保持 409 行不变，把三列改为"可解析"的两种之一：①指向 `data/source_archive/legacy_reid_v2/gallery/...`（若图片已归档）；②留空并把原值写入新列 `source_path_original_deleted` | 保留历史事实、不伪造路径 | 需人工确认哪些源图还存在 |
| 2 | 从 `data/gallery` 或 `outputs/stage3_seg_review` 重建源图到 `data/source_archive/` | 溯源恢复 | 体积增加、且部分 9_26 样本不可重建 |
| 3 | 重跑 `build_reid_v2_dataset.py`（阶段 1.2 完成后） | 一步到位 | 会覆盖 `data/reid_v2/images`，**必须先在 `_scratch` 生成再对比 SHA256** |

同时为每行补 `source_sha256`（若源图可定位），使"图像→源图→耳标证据"可校验。

验收：`awk -F, 'NR>1{print $22}' data/reid_v2/manifests/all_samples.csv` 的每一行都是空或存在路径。

### 1.4 清理 11 条断链（只删链接，不动目标）

| 断链 | 处理 |
|---|---|
| `outputs/formal_update_.../candidate/migrate/data/source_archive/legacy_reid_v2/gallery` | 随阶段 2 一起移入 `_scratch`，链接本身可删（仅演练产物） |
| `archive/legacy_pipeline/step4_legacy/step4b4_.../images/*.jpg`（10 条） | 保留，在目录内写 `BROKEN_LINKS.md` 说明；或改为指向现有 `data/images/` 同帧名的相对链接（需确认帧是否存在） |

---

## 4. 阶段 2：临时/测试产物隔离

| 旧路径 | 新路径 | 动作 | 体量 | 依据 |
|---|---|---|---:|---|
| `outputs/formal_update_20261210T200850/` | `outputs/_scratch/migration_candidate_20261210T200850/` | `mv`（目录名去掉 timestamp 重复） | 290 MB / 733 | 迁移演练候选，与正式数据重复 694 处 |
| `outputs/toy_baseline/run_20261210T220938_2871861/` | `outputs/_scratch/toy_baseline_20261210T220938/` | `mv` | 324 KB / 9 | 测试结果，非正式 |
| `scripts/__pycache__/` | 不迁移，直接忽略（`.gitignore` 已覆盖） | — | 92 KB | 可重建 |
| `archive/project_history/temporary_files/` | 保持 | — | 1.8 MB | 已是归档区 |

预演命令：

```bash
mkdir -p outputs/_scratch
rsync -avn outputs/formal_update_20261210T200850/ outputs/_scratch/migration_candidate_20261210T200850/ | head -30
rsync -avn outputs/toy_baseline/run_20261210T220938_2871861/ outputs/_scratch/toy_baseline_20261210T220938/ | head
```

验收：`reports/TOY_BASELINE_*.md` 中的产物路径引用同步更新；`outputs/` 顶层只剩 `00_audit`、`01_segmentation`、`02_bindings`、`03_visual_database`、`09_reid_baseline`、`10_cross_date_925_926`、`stage3_seg_review`、`_scratch`。

---

## 5. 阶段 3：重复副本收敛（需逐项人工确认）

> 原则：先确认引用，再决定"保留哪一份"；收敛手段优先 **硬链接**（`cp -al` / `ln`），其次"移入 archive"，**不删除**。

| # | 重复组 | 建议保留 | 收挡动作 | 可回收 |
|---|---|---|---|---|
| D1 | `models/cow_segmentation/{cow_yolov8s,yolov8s_best}.{pt,onnx}` ↔ `archive/old_versions/models_detector/` | `models/`（`registry.yaml` 登记的唯一真源） | `archive/old_versions/models_detector/` 内改为硬链接或写 `DUPLICATE_OF.md` | 约 136 MB |
| D2 | `models/ear_tag/eartag_yolov8n.pt` ↔ `archive/old_versions/models_detector/eartag_yolov8n.pt` | `models/ear_tag/` | 同上 | 6.5 MB |
| D3 | `outputs/01_segmentation/{9_25,9_25_expanded}/masks` ↔ `archive/old_versions/m1_3_run_2026-12-08/.../masks`（999 个同名同内容） | 待定（`outputs/01_segmentation` 被 m0_10/m0_11/m1_3 引用） | 先把 archive 侧改硬链接 | 约 2.9 GB |
| D4 | `outputs/02_bindings/{C2_expanded,C3_expanded}` ↔ `archive/project_history/old_outputs/m1_3_phase_c_binding_expanded` | `outputs/02_bindings`（被引用） | archive 侧写说明或硬链接 | 约 0.45 GB |
| D5 | `data/annotations/*/images` ↔ `data/images`（1,050 个硬链接） | 现状（已是硬链接） | 无需处理，仅在新清单中标注 | 0 |
| D6 | `outputs/stage3_seg_review` ↔ `data/gallery`（图库为审核结果的拷贝） | 两者都保留（一份审核源、一份正式图库） | 无需处理，属设计 | 0 |

预演命令（D1 为例，改为硬链接而非删除）：

```bash
# 先确认 registry 中登记的是 models/ 侧
grep -n "cow_yolov8s\|yolov8s_best" models/registry.yaml

# 预演：确认两两 MD5 相同
md5sum models/cow_segmentation/*.{pt,onnx} archive/old_versions/models_detector/*.{pt,onnx}

# 执行（示例，需人工确认后）：移动到备份名再建硬链接
# mv archive/old_versions/models_detector/cow_yolov8s.pt{,.bak}
# ln models/cow_segmentation/cow_yolov8s.pt archive/old_versions/models_detector/cow_yolov8s.pt
```

验收：`stat -c %h` 显示链接数为 2；`md5sum` 不变；`models/registry.yaml` 校验通过（`tests/test_registry.py`）。

---

## 6. 阶段 4：目录归位（对应 proposed 方案 A 的 A1–A6）

| # | 旧路径 | 新路径 | 动作 | 体量 | 需同步修改 |
|---|---|---|---:|---|
| A1 | `data/identity_gallery/` | `data/gallery/identity_view/` | `git mv`/`mv` | 1.3 MB | `reports/identity_gallery_viewer/viewer_data.js` 内的相对引用、`data/identity_gallery/README.md` 中的路径说明、`scripts/build_925_gallery_viewer.py` |
| A2 | `data/ear_tag_evidence/9_25/`、`9_25_expanded/` | `data/identity/evidence/9_25/`、`9_25_expanded/` | `mv` | 276 MB | `scripts/m0_08_extract_anchor_frames.py`、`scripts/m1_3_step1_ear_tag_evidence_audit.py`、`reports/CROSS_PROJECT_ANALYSIS.md` |
| A3 | `data/reid_v2/recovery_9_26/` | `data/identity/evidence/9_26_recovery/` | `mv` | 2.6 MB | `scripts/recover_926_samples.py` |
| A4 | `data/images/` | `data/interim/frames/` | `mv` | 7.1 GB | 15 个脚本（`01_import_frames.py`、`m0_02`、`m0_03`、`m0_05`、`04_select_annotation.py` 等） |
| A5 | `outputs/01_segmentation/` | `data/interim/segmentation/` | `mv` | 5.5 GB | 27 个脚本（`m0_10`、`m0_11`、`m1_3_phase_b*`、`00_reorganize_project.py` 等） |
| A6 | `data/identity_bank`（符号链接） | `archive/project_history/old_gallery_versions/identity_bank_v0.link` | 仅移动链接 | 0 | `data/README.md` |
| A7 | `data/source_archive/stage3_segmentation/quarantine/` | `data/gallery/quarantine/`（与图库隔离区合并） | `mv` | 88 MB | `scripts/v2_migrate_data.py` |

> A4/A5 是体积最大、引用最多的两步，**建议最后做**，且必须在阶段 6 的全链路验证之前完成。若短期内不打算重跑历史脚本，可以只做 A1/A2/A3/A6/A7。

---

## 7. 阶段 5：脚本分区与路径相对化

| 动作 | 内容 | 校验 |
|---|---|---|
| 5.1 脚本分区 | `scripts/v2/`（5 个）、`scripts/pipelines/`（01–07）、`scripts/legacy/`（50 个）；每个脚本头部加 `PROJECT_ROOT = Path(__file__).resolve().parents[N]` | 逐个 `python -m py_compile` |
| 5.2 去绝对路径 | 29 处 `/data1/cow_multiview_new/...` 改为 `configs/*.yaml` + `.env` 解析 | `pytest tests/test_no_abs_paths.py -q` |
| 5.3 manifest 相对化 | `gallery_manifest.csv` 增 `rel_*` 列；`features/index/*.csv` 的 `feature_path` 改相对；`identity_gallery/index.csv` 的 `crop_path` 改相对并保留 `source_*` | 自定义校验脚本逐行 `test -e` |
| 5.4 废弃脚本标注 | `scripts/build_identity_data_index.py`、`configs/project.yaml` 加 `DEPRECATED` 头注释 | 人工确认 |

> 注意：50 个 legacy 脚本依赖"以项目根为基准的相对路径"，物理移动会断路径（`scripts/legacy/README.md` 已说明）。因此 5.1 必须与 5.2 同时做，或改为"只加前缀标记、不移动"。

---

## 8. 阶段 6：全链路验证

```bash
# 6.1 结构校验
PYTHONPATH=src pytest tests -q

# 6.2 身份链一致性（应全部为 0 差异）
python scripts/v2_gallery_stats.py                  # 只读统计
python scripts/audit_v2_data_assets.py              # 只读审计 → outputs/00_audit/v2_migration

# 6.3 图库逐行文件校验（示例，只读）
awk -F, 'NR>1{print $24; print $25}' data/gallery/gallery_manifest.csv | while read f; do
  [ -z "$f" ] || [ -e "$f" ] || echo "MISSING $f"
done | head

# 6.4 V2 数据集校验
awk -F, 'NR>1{print $19}' data/reid_v2/manifests/all_samples.csv | while read p; do
  [ -e "$p" ] || echo "MISSING $p"
done | wc -l     # 期望 39（与 file_status=missing 一致）

# 6.5 断链校验（期望仅剩 archive 内 10 条）
find . -path ./.git -prune -o -type l -print | while read l; do [ -e "$l" ] || echo "$l"; done

# 6.6 体积对比
du -sh data outputs archive > /tmp/snapshot_sizes_after.txt
diff /tmp/snapshot_sizes_before.txt /tmp/snapshot_sizes_after.txt
```

验收标准：
1. `pytest` 全绿；
2. 6.3 无输出（图库无缺失）；
3. 6.4 输出恒为 39；
4. 6.5 只剩 archive 内已知 10 条；
5. `outputs/10_cross_date_925_926` 的 `cross_date_predictions.csv` 与迁移前 SHA256 一致。

---

## 9. 回滚方案

| 阶段 | 回滚方式 |
|---|---|
| 1.1 | `git checkout -- src/cow_reid` 的反向操作：`git rm -r src/cow_reid`（或切回基线 commit） |
| 1.2 | 删除新建的 `src/ctreid/`（不影响数据） |
| 1.3 | 用 `backups/` 中的备份或 `git checkout -- data/reid_v2/manifests/` 还原 |
| 2、4 | `mv` 逆向执行；执行前记录 `mv` 命令到 `reports/migration_log_*.md` |
| 3 | 硬链接回退：`rm 链接 && mv xxx.bak 原名` |
| 全局 | `git status` 对照 `/tmp/git_status_before.txt`；数据类改动以 `reports/migration_checksums_before.txt` 为准 |

---

## 10. 明确禁止的操作（本次审计中同样未执行）

1. 删除 `data/`、`models/`、`outputs/09_*`、`outputs/10_*`、`outputs/stage3_seg_review/decisions/`、`backups/` 中任何文件。
2. 覆盖 `gallery_manifest.csv`、`identity_*.csv`、`reid_v2/manifests/*.csv` 的既有列与行。
3. 重命名 `9_25`/`9_26` 样本 ID 或 Ear ID。
4. 把 9_26 的 `auto_confirmed` 升级为 `confirmed`。
5. 把 87 个 OCR 候选编号当作 87 个身份。
6. 移动或删除人工审核记录（`*_decisions.csv`、`review_*.csv`、`manual_review*.csv`）。
7. 清理 `cow_ear_tag_detection/` 或 `cow_multiview_new/models/` 下的任何内容。

---

## 11. 建议的最小可行路径（若只想先做一件事）

按"投入小、收益大、风险低"排序：

1. **阶段 1.1**（`git checkout -- src/cow_reid`，1 分钟，恢复 21 个脚本的导入能力）。
2. **阶段 2**（把 `formal_update` 与 `toy_baseline` 移到 `_scratch`，消除"正式 vs 临时"歧义）。
3. **阶段 1.3**（修复 `reid_v2` 的 1,227 个失效溯源路径）。
4. **阶段 3 D1/D2**（模型权重去重，回收约 142 MB）。
5. 其余（A1–A7、脚本分区）等 ReID 训练正式启动前再做。
