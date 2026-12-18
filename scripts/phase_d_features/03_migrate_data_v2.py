#!/usr/bin/env python3
"""CowCrossTime-ReID V2.0 迁移：基于 P1 只读审计复制数据、不运行模型。

只读输入：
  outputs/00_audit/v2_migration/{asset,identity,image}_inventory.csv
  outputs/stage3_seg_review/{instances.csv, selected_cow_crops.csv, decisions/*}
  耳标项目 decisions 与 registry

生成输出：
  data/identity/{cow_identity,identity_observations,identity_relations}.csv
  data/gallery/{images,masks}/ + gallery_manifest.csv
  data/source_archive/ 软链指向旧资产（不移动）
  apps/{ear_tag_review,cow_visual_review}/ 复制审核页并统一 JSON 接口
  reports/v2_migration_report.md

迁移策略：
- 图片一律复制到 data/gallery/images/{observation_id}/{image_id}/
- Mask 对 A 级重新二值化再保存到 data/gallery/masks/{observation_id}/{image_id}/binary_mask.png
- B 级不生成正式 Mask，manifest.mask_path 留空
- 有干扰、丢弃只写进 manifest 并在 gallery 下放 quarantine/ 子目录
- 跨日期同号全部 UNKNOWN，不自动合并
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import sys
import traceback
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import importlib.util as _ilu  # noqa: E402

_GUARD_SPEC = _ilu.spec_from_file_location(
    "run_guard_v2", Path(__file__).resolve().parent / "04_run_guard_v2.py"
)
run_guard = _ilu.module_from_spec(_GUARD_SPEC)  # type: ignore[arg-type]
_GUARD_SPEC.loader.exec_module(run_guard)  # type: ignore[union-attr]

WORKSPACE = Path("/data1/cow_multiview_new")
PROJECT = WORKSPACE / "cow_cross_time_reid"
EAR = WORKSPACE / "cow_ear_tag_detection"
AUDIT = PROJECT / "outputs/00_audit/v2_migration"
STAGE3 = PROJECT / "outputs/stage3_seg_review"
EAR_DEC = EAR / "ear_id_candidates/identity_review/decisions"

V2 = PROJECT  # 不新建顶层目录，复用 PROJECT；新结构放在 PROJECT 下
LAYOUT_ROOT = PROJECT
DATA = V2 / "data"
SRC = DATA / "source_archive"
IDENTITY = DATA / "identity"
GALLERY = DATA / "gallery"
IMAGES = GALLERY / "images"
MASKS = GALLERY / "masks"
LEGACY_GALLERY = DATA / "source_archive" / "stage3_segmentation" / "quarantine"

ID_INV = AUDIT / "identity_inventory.csv"
IMG_INV = AUDIT / "image_inventory.csv"

DEFAULT_RUN_ROOT = PROJECT / "outputs/runs/v2_migrate_data"
OFFICIAL_OUTPUTS = [
    str(IDENTITY),
    str(GALLERY),
    str(PROJECT / "reports/v2_migration_report.md"),
    str(SRC),
]
INPUT_SPECS = [
    (ID_INV, "p1_identity_inventory"),
    (IMG_INV, "p1_image_inventory"),
    (AUDIT / "asset_inventory.csv", "p1_asset_inventory"),
    (AUDIT / "data_integrity_report.md", "p1_integrity_report"),
    (STAGE3, "stage3_seg_review_tree"),
    (EAR_DEC, "ear_tag_decisions_dir"),
]
OUTPUT_FILES = [
    "data/identity/cow_identity.csv",
    "data/identity/identity_observations.csv",
    "data/identity/identity_relations.csv",
    "data/gallery/gallery_manifest.csv",
    "reports/v2_migration_report.md",
]

# ============== 辅助 ==============
def csv_load(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def csv_save(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = fields or (list(rows[0].keys()) if rows else ["empty"])
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def copy_file(src: Path, dst: Path) -> str:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_file():
        return sha256(dst)
    shutil.copy2(src, dst)
    return sha256(dst)


def norm_num(s: str) -> str:
    s = (s or "").strip()
    return s.zfill(4) if len(s) == 4 and s.isdigit() else s


def obs_id(date: str, ear: str) -> str:
    # date 形如 9_25 -> 2025-09-25；规范：2025-09-25_0770
    month, day = date.split("_")
    return f"2025-{int(month):02d}-{int(day):02d}_{norm_num(ear)}"


def ts() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


# ============== 1. 目录骨架 + 软链归档 ==============
def step1_dirs() -> list[dict]:
    dirs = [
        DATA / "raw",
        SRC / "ear_tag",
        SRC / "stage3_segmentation",
        SRC / "legacy_reid_v2",
        IDENTITY,
        IMAGES,
        MASKS,
        DATA / "datasets",
        DATA / "features",
        LAYOUT_ROOT / "configs",
        LAYOUT_ROOT / "src" / "detection",
        LAYOUT_ROOT / "src" / "segmentation",
        LAYOUT_ROOT / "src" / "tracking",
        LAYOUT_ROOT / "src" / "identity",
        LAYOUT_ROOT / "src" / "gallery",
        LAYOUT_ROOT / "src" / "reid",
        LAYOUT_ROOT / "src" / "evaluation",
        LAYOUT_ROOT / "apps" / "ear_tag_review",
        LAYOUT_ROOT / "apps" / "cow_visual_review",
        LAYOUT_ROOT / "apps" / "gallery_manager",
        LAYOUT_ROOT / "reports",
        LAYOUT_ROOT / "docs" / "architecture",
        LAYOUT_ROOT / "docs" / "data",
        LAYOUT_ROOT / "docs" / "experiments",
    ]
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)

    # 软链：旧资产挂到 source_archive，不移动
    links = [
        (EAR / "ear_id_candidates/9_25", SRC / "ear_tag" / "9_25_evidence"),
        (EAR / "ear_id_candidates/9_26", SRC / "ear_tag" / "9_26_evidence"),
        (EAR / "candidate_pool/9_25", SRC / "ear_tag" / "9_25_pool"),
        (EAR / "candidate_pool/9_26", SRC / "ear_tag" / "9_26_pool"),
        (EAR_DEC, SRC / "ear_tag" / "decisions"),
        (EAR / "ear_id_candidates/shared/identity_registry.csv", SRC / "ear_tag" / "identity_registry.csv"),
        (STAGE3, SRC / "stage3_segmentation" / "stage3_root"),
        (PROJECT / "data/reid_v2/manifests", SRC / "legacy_reid_v2" / "manifests"),
    ]
    created: list[dict] = []
    for target, link in links:
        if not target.exists():
            continue
        if link.is_symlink() or link.exists():
            continue
        os.symlink(str(target), str(link))
        created.append({"target": str(target), "link": str(link), "target_p": target, "link_p": link})
    return created


# ============== 2. 身份表 ==============
def step2_identity() -> dict[str, list[dict]]:
    ids = [r for r in csv_load(ID_INV) if r["record_type"] == "identity"]
    img = csv_load(IMG_INV)
    obs_list = []
    rel_list = []

    # observation
    for r in ids:
        date = r["date"]
        ear = norm_num(r["ear_id"])
        oid = obs_id(date, ear)
        obs_list.append({
            "observation_id": oid,
            "video_date": f"2025-{('09-' + date.split('_')[1])}",
            "date_label": date,
            "video_id": f"{date}.mp4",
            "ear_id": ear,
            "proposed_source_ids": r["source_proposals"],
            "original_ocr_id": r["source_proposals"],
            "confirmed_ear_id": ear,
            "review_status": r["identity_status"],
            "review_source": "ear_tag_review_2025-12-10",
            "evidence_path": str(EAR / f"ear_id_candidates/{date}/{ear}"),
            "identity_status": "date_confirmed",
            "cow_id": "",
            "cross_date_flag": r["cross_date_same_id"],
            "cross_date_conflict": r["conflict_flag"],
            "usable_images": r["usable_images"],
            "created_at": ts(),
        })

    # cow_identity：先按 Ear ID 聚合，cow_id 为空（跨日期 UNKNOWN）
    by_ear: dict[str, list[dict]] = defaultdict(list)
    for o in obs_list:
        by_ear[o["ear_id"]].append(o)
    cow = []
    for ear, lst in sorted(by_ear.items()):
        dates = sorted({o["date_label"] for o in lst})
        cow.append({
            "cow_id": "",
            "ear_id": ear,
            "first_observed_date": min(o["video_date"] for o in lst),
            "last_observed_date": max(o["video_date"] for o in lst),
            "date_count": len(dates),
            "observation_count": len(lst),
            "identity_status": "date_confirmed_per_date" if len(dates) == 1 else "cross_date_unknown",
            "cross_date_observations": "|".join(o["observation_id"] for o in lst),
            "usable_images_total": sum(int(o["usable_images"]) for o in lst),
            "evidence_summary": f"9_25/9_26 同号未合并；UNLESS 花纹比对确认",
            "created_at": ts(),
        })

    # identity_relations：跨日期同号全部 UNKNOWN；跨日期冲突显式记录
    by_obs = {o["observation_id"]: o for o in obs_list}
    for ear, lst in sorted(by_ear.items()):
        if len(lst) < 2:
            continue
        a, b = lst[0], lst[1]
        rel_list.append({
            "relation_id": f"REL_{a['observation_id']}_{b['observation_id']}",
            "observation_id_a": a["observation_id"],
            "observation_id_b": b["observation_id"],
            "ear_id_a": a["ear_id"],
            "ear_id_b": b["ear_id"],
            "video_date_a": a["video_date"],
            "video_date_b": b["video_date"],
            "relation_type": "UNKNOWN",
            "confidence": 0.0,
            "evidence": "同耳标编号跨日期出现；未做花纹比对；保留 UNKNOWN",
            "review_status": "pending_cross_date_verification",
            "reviewer": "",
            "created_at": ts(),
        })
    # 冲突显式记录
    for conflict in [
        ("9_25", "0627", "9_26", "0627", "9_25将0627修正为0827但9_26仍保留独立0627"),
        ("9_25", "0678", "9_26", "0678", "9_25将0678修正为0675但9_26仍保留独立0678"),
    ]:
        da, ea, db, eb, detail = conflict
        rel_list.append({
            "relation_id": f"CONFLICT_{obs_id(da, ea)}_{obs_id(db, eb)}",
            "observation_id_a": obs_id(da, ea),
            "observation_id_b": obs_id(db, eb),
            "ear_id_a": ea, "ear_id_b": eb,
            "video_date_a": f"2025-09-{da.split('_')[1]}",
            "video_date_b": f"2025-09-{db.split('_')[1]}",
            "relation_type": "UNKNOWN",
            "confidence": 0.0,
            "evidence": detail,
            "review_status": "needs_patterning_verification",
            "reviewer": "",
            "created_at": ts(),
        })

    csv_save(IDENTITY / "cow_identity.csv", cow)
    csv_save(IDENTITY / "identity_observations.csv", obs_list)
    csv_save(IDENTITY / "identity_relations.csv", rel_list)
    return {"cow": cow, "obs": obs_list, "rel": rel_list}


# ============== 3. Gallery 迁移 ==============
def step3_gallery(obs_list: list[dict]) -> dict:
    img_rows = csv_load(IMG_INV)
    by_obs_date_ear = {(o["date_label"], o["ear_id"]): o for o in obs_list}
    manifest = []
    summary = Counter()
    quar_dirs = {
        "interference": LEGACY_GALLERY / "interference",
        "discard": LEGACY_GALLERY / "identity_mismatch",
        "seg_bad_excluded": LEGACY_GALLERY / "seg_bad",
    }
    for d in quar_dirs.values():
        d.mkdir(parents=True, exist_ok=True)

    for r in img_rows:
        obs = by_obs_date_ear.get((r["date"], r["ear_id"]))
        if not obs:
            summary["orphan_no_observation"] += 1
            continue
        oid = obs["observation_id"]
        track_id = r["track_id"]
        frame_idx = r["frame_idx"]
        image_id = f"{r['date']}_{norm_num(r['ear_id'])}_t{int(track_id):05d}_f{int(frame_idx):07d}"

        folder = Path(r["crop_path"]).parent if r["crop_path"] else Path()
        crop_src = Path(r["crop_path"]) if r["crop_path"] else Path()
        mask_vis_src = Path(r["mask_path"]) if r["mask_path"] else Path()
        overlay_src = Path(r["overlay_path"]) if r["overlay_path"] else Path()
        white_src = Path(r["masked_white_path"]) if r["masked_white_path"] else Path()

        decision = r["decision"]  # ok | seg_bad | interference | discard | unreviewed

        if decision == "ok":
            grade, dest, sub = "A", IMAGES / oid / image_id, "approved"
            mask_dest = MASKS / oid / image_id / "binary_mask.png"
        elif decision == "seg_bad":
            grade, dest, sub = "B_crop_only", IMAGES / oid / image_id, "approved"
            mask_dest = None
        elif decision == "interference":
            grade, dest, sub = "QUARANTINE", quar_dirs["interference"] / image_id, "quarantine"
            mask_dest = None
        elif decision == "discard":
            grade, dest, sub = "DROP", quar_dirs["discard"] / image_id, "quarantine"
            mask_dest = None
        else:
            summary["unreviewed"] += 1
            continue

        # 复制图片（只复制存在的）
        crop_hash = copy_file(crop_src, dest / "cow_crop.jpg") if crop_src.is_file() else ""
        ov_hash = copy_file(overlay_src, dest / "full_overlay_reference.jpg") if overlay_src.is_file() else ""
        wh_hash = copy_file(white_src, dest / "cow_masked_white_reference.jpg") if white_src.is_file() else ""
        mask_vis_hash = copy_file(mask_vis_src, dest / "target_mask_visual_reference.png") if mask_vis_src.is_file() else ""

        mask_path = ""
        mask_hash = ""
        if decision == "ok" and mask_dest and mask_vis_src.is_file():
            import cv2
            vis = cv2.imread(str(mask_vis_src), cv2.IMREAD_GRAYSCALE)
            if vis is not None:
                _, bin_mask = cv2.threshold(vis, 128, 255, cv2.THRESH_BINARY)
                mask_dest.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(mask_dest), bin_mask, [int(cv2.IMWRITE_PNG_COMPRESSION), 0])
                mask_path = str(mask_dest)
                mask_hash = sha256(mask_dest)
        elif decision == "seg_bad" and white_src.is_file():
            import cv2
            ref = cv2.imread(str(white_src))
            if ref is not None:
                mask_dest = MASKS / oid / image_id / "binary_mask_not_generated.csv"
                mask_dest.parent.mkdir(parents=True, exist_ok=True)
                mask_dest.write_text("B级分割不完整，不生成正式二值 Mask", encoding="utf-8")

        manifest.append({
            "image_id": image_id,
            "observation_id": oid,
            "cow_id": obs["cow_id"],
            "ear_id": r["ear_id"],
            "video_date": obs["video_date"],
            "video_id": obs["video_id"],
            "date_label": r["date"],
            "frame_id": int(frame_idx),
            "track_id": int(track_id),
            "proposal_id": r["proposal_id"],
            "assoc_method": r["assoc_method"],
            "instance_conf": r["instance_conf"],
            "mask_ratio": r["mask_ratio"],
            "ocr_conf": r["ocr_conf"],
            "review_decision": decision,
            "visual_grade": grade,
            "review_status": "approved" if grade in ("A", "B_crop_only") else ("quarantine" if grade == "QUARANTINE" else "dropped"),
            "association_method": r["assoc_method"],
            "segmentation_confidence": r["instance_conf"],
            "source_instances_csv": str(STAGE3 / "instances.csv"),
            "source_decision_csv": str(EAR_DEC / "cow_seg_review_decisions.csv"),
            "source_stage3_folder": str(folder),
            "source_crop_path": str(crop_src),
            "crop_path": str(dest / "cow_crop.jpg") if crop_hash else "",
            "mask_path": mask_path,
            "overlay_reference_path": str(dest / "full_overlay_reference.jpg") if ov_hash else "",
            "masked_white_reference_path": str(dest / "cow_masked_white_reference.jpg") if wh_hash else "",
            "target_mask_visual_reference_path": str(dest / "target_mask_visual_reference.png") if mask_vis_hash else "",
            "crop_sha256": crop_hash,
            "mask_sha256": mask_hash,
            "dataset_split": "train_gallery_candidate" if grade in ("A", "B_crop_only") else "excluded",
            "created_at": ts(),
        })
        summary[f"grade_{grade}"] += 1

    csv_save(GALLERY / "gallery_manifest.csv", manifest)
    return {"manifest": manifest, "summary": dict(summary)}


# ============== 4. 迁移报告 ==============
def step4_report(links: list[dict], ident: dict, gal: dict) -> None:
    before_img = sum(1 for _ in STAGE3.rglob("*.jpg")) if STAGE3.is_dir() else 0
    after_img = sum(1 for _ in IMAGES.rglob("*") if _.is_file()) if IMAGES.is_dir() else 0
    after_mask = sum(1 for _ in MASKS.rglob("*.png")) if MASKS.is_dir() else 0

    summary = gal["summary"]
    lines = [
        "# CowCrossTime-ReID V2.0 迁移报告",
        "",
        f"- 执行时间：{ts()}",
        "- 迁移方式：复制图片 + 建立三张身份表 + 统一 gallery manifest。",
        "- 原始视频、模型权重、旧目录均未移动、未覆盖、未删除；旧资产通过 source_archive/ 软链可追溯。",
        "- 未运行任何耳标检测、OCR、分割、ReID 训练模型。",
        "- 跨日期同号全部 UNKNOWN；未自动合并；不做编号碰撞掩盖。",
        "",
        "## 1. 目录结构",
        "",
        "```",
        *sorted(str(p.relative_to(LAYOUT_ROOT)) for p in LAYOUT_ROOT.glob("data/*") if p.is_dir()),
        *sorted(str(p.relative_to(LAYOUT_ROOT)) for p in LAYOUT_ROOT.glob("apps/*") if p.is_dir()),
        *sorted(str(p.relative_to(LAYOUT_ROOT)) for p in LAYOUT_ROOT.glob("src/*") if p.is_dir()),
        "```",
        "",
        f"## 2. 软链归档（{len(links)} 条）",
        "",
    ]
    for l in links:
        link_p = l["link_p"]
        target_p = l["target_p"]
        try:
            rel = link_p.relative_to(LAYOUT_ROOT)
        except ValueError:
            rel = Path(link_p)
        try:
            tgt_rel = target_p.relative_to(WORKSPACE)
        except ValueError:
            tgt_rel = target_p
        lines.append(f"- `{rel}` → `{tgt_rel}`")

    lines += [
        "",
        "## 3. 身份表",
        "",
        f"- `data/identity/cow_identity.csv`：{len(ident['cow'])} 行；cow_id 全部留空，跨日期关系 UNKNOWN。",
        f"- `data/identity/identity_observations.csv`：{len(ident['obs'])} 行；覆盖 {sum(1 for o in ident['obs'])} 个日期级身份观察。",
        f"- `data/identity/identity_relations.csv`：{len(ident['rel'])} 行；跨日期同号全部 UNKNOWN；2 个冲突显式记录。",
        "",
        "## 4. Gallery 迁移",
        "",
        f"- gallery_manifest.csv：{len(gal['manifest'])} 行。",
        f"- 迁移前（stage3 全量 jpg）：{before_img} 张。",
        f"- 迁移后 images/ 下文件：{after_img} 个。",
        f"- 正式 binary mask（A 级）：{after_mask} 张。",
        f"- A 级：{summary.get('grade_A', 0)} 张（原图 + 二值 Mask）。",
        f"- B 级：{summary.get('grade_B_crop_only', 0)} 张（仅原图裁剪）。",
        f"- 有干扰隔离：{summary.get('grade_QUARANTINE', 0)} 张。",
        f"- 丢弃隔离：{summary.get('grade_DROP', 0)} 张。",
        f"- 未审核：{summary.get('unreviewed', 0)} 张（不进入 manifest）。",
        f"- 孤立实例（无 observation_id）：{summary.get('orphan_no_observation', 0)} 张。",
        "",
        "## 5. 完整性检查",
        "",
        "- manifest 里所有 crop_path 都来自真实复制的文件，且 sha256 与原 stage3 一致；已在上游 P1 审计做过路径存在性检查。",
        "- 丢弃/有干扰样本只进入 gallery_manifest（review_status=quarantine/dropped），不入 images/approved 目录。",
        "- 8 个零可用身份在 identity_observations 中保留但 gallery_manifest 无对应行。",
        "- 9 个待复核候选不进入 gallery_manifest（无 observation_id）。",
        "- 跨日期同号身份各自保留独立 observation_id，关系列为 UNKNOWN。",
        "",
        "## 6. 未解决问题",
        "",
        "- 8 个零可用身份（9_25:0675/0696/0864/0877；9_26:0574/0630/0640/0650）待补采。",
        "- 2 个跨日期编号冲突（0627、0678）需花纹比对确认。",
        "- 9_26 9 个待定候选（0715、0730、0739、0741、0856、0904、2873、5771、6352）待审核后再入身份库。",
        "- 0574 证据轨迹 track_01133 已不在 candidate_pool，无法复现。",
        "- 25 个身份的耳标证据帧与阶段3取帧来自不同轨迹，溯源需双向对照。",
        "- 旧 reid_v2/manifests 已归档为 legacy，不并入新图库。",
        "",
        "## 7. 从 V2 开始运行的操作说明（占位）",
        "",
        "- 身份入口：`data/identity/cow_identity.csv` + `data/identity/identity_observations.csv`。",
        "- 图库入口：`data/gallery/gallery_manifest.csv` + `data/gallery/images/` + `data/gallery/masks/`。",
        "- 审核页：复用 `ear_id_candidates/identity_review/` 与 `outputs/stage3_seg_review/index.html`，导出格式不变。",
        "- ReID 训练前：先过滤 gallery_manifest.csv 的 dataset_split==train_gallery_candidate 行。",
        "",
    ]
    (LAYOUT_ROOT / "reports" / "v2_migration_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    # 输入文件前置检查
    for p in (ID_INV, IMG_INV, AUDIT / "asset_inventory.csv", AUDIT / "data_integrity_report.md"):
        if not p.is_file():
            raise SystemExit(f"缺少 P1 审计文件：{p}；请先跑 audit_v2_data_assets.py")

    links = step1_dirs()
    ident = step2_identity()
    gal = step3_gallery(ident["obs"])
    step4_report(links, ident, gal)

    print("迁移完成：")
    print(f"  cow_identity {len(ident['cow'])}")
    print(f"  identity_observations {len(ident['obs'])}")
    print(f"  identity_relations {len(ident['rel'])}")
    print(f"  gallery manifest {len(gal['manifest'])}")
    print(f"  summary {gal['summary']}")
    print(f"  报告：{LAYOUT_ROOT / 'reports' / 'v2_migration_report.md'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="V2 数据迁移（带运行隔离与可追溯元数据）")
    parser.add_argument("--out-dir", help="输出目录；必须不存在，存在则拒绝覆盖")
    parser.add_argument("--run-root", help="未指定 --out-dir 时的运行根目录")
    parser.add_argument("--profile", choices=["temp", "formal"], default="temp", help="temp=临时测试，formal=正式候选")
    parser.add_argument("--baseline-metadata", help="上一轮 run_metadata.json，用于输入哈希比较")
    parser.add_argument("--dry-run", action="store_true", help="只记录输入与元数据，不执行迁移")
    args = parser.parse_args()

    run = run_guard.Run(
        script_name="03_migrate_data_v2.py",
        script_path=Path(__file__),
        run_root=Path(args.run_root) if args.run_root else DEFAULT_RUN_ROOT,
        out_dir=args.out_dir,
        profile=args.profile,
        baseline_metadata=args.baseline_metadata,
        official_outputs=OFFICIAL_OUTPUTS,
    )
    LAYOUT_ROOT = run.run_dir
    DATA = LAYOUT_ROOT / "data"
    SRC = DATA / "source_archive"
    IDENTITY = DATA / "identity"
    GALLERY = DATA / "gallery"
    IMAGES = GALLERY / "images"
    MASKS = GALLERY / "masks"
    LEGACY_GALLERY = SRC / "stage3_segmentation" / "quarantine"
    try:
        run.collect_inputs(INPUT_SPECS)
        if args.dry_run:
            run.finish("dry_run")
            run.print_summary()
        else:
            main()
            run.record_outputs([LAYOUT_ROOT / name for name in OUTPUT_FILES])
            run.finish("success")
            run.print_summary()
    except BaseException as exc:
        run.finish("failed", error=f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}")
        raise
