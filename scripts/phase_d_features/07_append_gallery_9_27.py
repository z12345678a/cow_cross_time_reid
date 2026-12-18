#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""9_27 审核合格的牛体样本追加进入正式图库（只追加，不改 9_25/9_26 任何行）。

输入：
  outputs/stage3_seg_review_9_27/instances.csv
  ear_id_candidates/identity_review/decisions/cow_seg_review_927_decisions.csv
  outputs/stage3_seg_review_9_27/9_27/<ear>/<track_dir>_f<frame>/ 下的裁剪图

输出（追加）：
  data/gallery/images/、data/gallery/masks/、data/gallery/gallery_manifest.csv
  data/identity/identity_observations.csv
  data/source_archive/stage3_segmentation_9_27/quarantine/（干扰/错配）
  reports/gallery_append_9_27.md

规则与 9_25/9_26 迁移一致：
  ok        -> A 级 approved，生成二值 Mask
  seg_bad   -> B 级 approved，只用原图裁剪，不生成 Mask
  interference -> QUARANTINE，隔离
  discard   -> DROP，隔离到 identity_mismatch
幂等：image_id 已存在的行跳过。
"""

from __future__ import annotations

import csv
import hashlib
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

PROJECT = Path("/data1/cow_multiview_new/cow_cross_time_reid")
EAR = Path("/data1/cow_multiview_new/cow_ear_tag_detection")

import argparse
_ap = argparse.ArgumentParser()
_ap.add_argument("--date", default="9_27", help="视频日期，如 9_28")
DATE_LABEL = _ap.parse_args().date
TAG = DATE_LABEL.replace("_", "")
_m, _d = DATE_LABEL.split("_")
VIDEO_DATE = f"2025-{int(_m):02d}-{int(_d):02d}"
VIDEO_ID = f"{DATE_LABEL}.mp4"

STAGE3 = PROJECT / f"outputs/stage3_seg_review_{DATE_LABEL}"
DEC_CSV = EAR / f"ear_id_candidates/identity_review/decisions/cow_seg_review_{TAG}_decisions.csv"
EAR_DEC = EAR / f"ear_id_candidates/identity_review/decisions/ear_tag_review_{TAG}_decisions.csv"
DATA = PROJECT / "data"
GALLERY = DATA / "gallery"
IMAGES = GALLERY / "images"
MASKS = GALLERY / "masks"
QUAR = DATA / "source_archive" / f"stage3_segmentation_{DATE_LABEL}" / "quarantine"
MANIFEST = GALLERY / "gallery_manifest.csv"
OBS = DATA / "identity" / "identity_observations.csv"
REPORT = PROJECT / f"reports/gallery_append_{DATE_LABEL}.md"

CREATED = datetime.now().astimezone().isoformat(timespec="seconds")


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def copy_file(src: Path, dst: Path) -> str:
    if not src.is_file():
        return ""
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(src.read_bytes())
    return sha256(dst)


def rel(p: Path | str) -> str:
    """统一写项目相对路径，与 9_25/9_26 历史行保持一致。"""
    q = Path(p)
    if q.is_absolute():
        try:
            return str(q.relative_to(PROJECT))
        except ValueError:
            return str(q)
    return str(q)


def main() -> None:
    instances = read_csv(STAGE3 / "instances.csv")
    decisions = read_csv(DEC_CSV)
    inst = {(r["date"], r["ear_id"], r["track_id"], r["frame_idx"]): r for r in instances}

    manifest = read_csv(MANIFEST)
    fields = list(manifest[0].keys())
    existing_ids = {r["image_id"] for r in manifest}
    obs_rows = read_csv(OBS)
    obs_fields = list(obs_rows[0].keys())
    existing_obs = {r["observation_id"] for r in obs_rows}

    # 已确认编号的原始 proposed 来源（用于 observation 记录）
    proposed_by_final: dict[str, list[str]] = defaultdict(list)
    for r in read_csv(EAR_DEC):
        if r["decision"].strip() in {"confirmed", "corrected"}:
            final = (r["final_ear_id"].strip() or r["proposed_ear_id"].strip())
            if final:
                proposed_by_final[final].append(r["proposed_ear_id"].strip())

    added, skipped = [], 0
    per_ear = defaultdict(Counter)
    for d in decisions:
        key = (d["date"], d["ear_id"], d["track_id"], d["frame_idx"])
        base = inst.get(key)
        decision = d["decision"].strip()
        if not base or not decision:
            skipped += 1
            continue
        ear_id = d["ear_id"]
        track_id = int(d["track_id"])
        frame_idx = int(d["frame_idx"])
        image_id = f"{DATE_LABEL}_{ear_id}_t{track_id:05d}_f{frame_idx:07d}"
        if image_id in existing_ids:
            skipped += 1
            continue

        folder = STAGE3 / d["date"] / ear_id / f"{base['track_dir']}_f{frame_idx}"
        crop_src = folder / "cow_crop.jpg"
        mask_vis_src = folder / "target_mask.jpg"
        overlay_src = folder / "full_overlay.jpg"
        white_src = folder / "cow_masked_white.jpg"
        oid = f"{VIDEO_DATE}_{ear_id}"

        if decision == "ok":
            grade, dest, status = "A", IMAGES / oid / image_id, "approved"
            mask_dest = MASKS / oid / image_id / "binary_mask.png"
        elif decision == "seg_bad":
            grade, dest, status = "B_crop_only", IMAGES / oid / image_id, "approved"
            mask_dest = None
        elif decision == "interference":
            grade, dest, status = "QUARANTINE", QUAR / "interference" / image_id, "quarantine"
            mask_dest = None
        else:  # discard
            grade, dest, status = "DROP", QUAR / "identity_mismatch" / image_id, "dropped"
            mask_dest = None

        crop_hash = copy_file(crop_src, dest / "cow_crop.jpg")
        ov_hash = copy_file(overlay_src, dest / "full_overlay_reference.jpg")
        wh_hash = copy_file(white_src, dest / "cow_masked_white_reference.jpg")
        mv_hash = copy_file(mask_vis_src, dest / "target_mask_visual_reference.png")

        mask_path = mask_hash = ""
        if decision == "ok" and mask_dest is not None and mask_vis_src.is_file():
            import cv2
            vis = cv2.imread(str(mask_vis_src), cv2.IMREAD_GRAYSCALE)
            if vis is not None:
                _, bin_mask = cv2.threshold(vis, 128, 255, cv2.THRESH_BINARY)
                mask_dest.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(mask_dest), bin_mask, [int(cv2.IMWRITE_PNG_COMPRESSION), 0])
                mask_path = str(mask_dest)
                mask_hash = sha256(mask_dest)
        elif decision == "seg_bad":
            note = MASKS / oid / image_id / "binary_mask_not_generated.csv"
            note.parent.mkdir(parents=True, exist_ok=True)
            note.write_text("B级分割不完整，不生成正式二值 Mask", encoding="utf-8")

        manifest.append({
            "image_id": image_id,
            "observation_id": oid,
            "cow_id": "",
            "ear_id": ear_id,
            "video_date": VIDEO_DATE,
            "video_id": VIDEO_ID,
            "date_label": DATE_LABEL,
            "frame_id": frame_idx,
            "track_id": track_id,
            "proposal_id": base.get("proposal_id", ""),
            "assoc_method": base.get("assoc_method", ""),
            "instance_conf": base.get("instance_conf", ""),
            "mask_ratio": base.get("mask_ratio", ""),
            "ocr_conf": base.get("ocr_conf", ""),
            "review_decision": decision,
            "visual_grade": grade,
            "review_status": status,
            "association_method": base.get("assoc_method", ""),
            "segmentation_confidence": base.get("instance_conf", ""),
            "source_instances_csv": rel(STAGE3 / "instances.csv"),
            "source_decision_csv": rel(DEC_CSV),
            "source_stage3_folder": rel(folder),
            "source_crop_path": rel(crop_src),
            "crop_path": rel(dest / "cow_crop.jpg") if crop_hash else "",
            "mask_path": rel(mask_path) if mask_path else "",
            "overlay_reference_path": rel(dest / "full_overlay_reference.jpg") if ov_hash else "",
            "masked_white_reference_path": rel(dest / "cow_masked_white_reference.jpg") if wh_hash else "",
            "target_mask_visual_reference_path": rel(dest / "target_mask_visual_reference.png") if mv_hash else "",
            "crop_sha256": crop_hash,
            "mask_sha256": mask_hash,
            "dataset_split": "train_gallery_candidate" if status == "approved" else "excluded",
            "created_at": CREATED,
        })
        existing_ids.add(image_id)
        added.append({"ear_id": ear_id, "decision": decision, "grade": grade, "status": status})
        per_ear[ear_id][decision] += 1

    # 追加身份观察
    approved_by_ear = Counter(a["ear_id"] for a in added if a["status"] == "approved")
    new_obs = 0
    for ear in sorted(per_ear):
        oid = f"{VIDEO_DATE}_{ear}"
        if oid in existing_obs:
            continue
        props = sorted(set(proposed_by_final.get(ear, [])) | ({ear} if not proposed_by_final.get(ear) else set()))
        obs_rows.append({
            "observation_id": oid,
            "video_date": VIDEO_DATE,
            "date_label": DATE_LABEL,
            "video_id": VIDEO_ID,
            "ear_id": ear,
            "proposed_source_ids": ",".join(props),
            "original_ocr_id": props[0] if props else ear,
            "confirmed_ear_id": ear,
            "review_status": "confirmed",
            "review_source": f"ear_tag_review_{TAG}",
            "evidence_path": str(EAR / "ear_id_candidates" / DATE_LABEL / ear),
            "identity_status": "date_confirmed",
            "cow_id": "",
            "cross_date_flag": "False",
            "cross_date_conflict": "False",
            "usable_images": approved_by_ear.get(ear, 0),
            "created_at": CREATED,
        })
        existing_obs.add(oid)
        new_obs += 1

    write_csv(MANIFEST, manifest, fields)
    write_csv(OBS, obs_rows, obs_fields)

    total = Counter(a["decision"] for a in added)
    grade = Counter(a["grade"] for a in added)
    ids_new = sorted(per_ear)
    lines = [
        f"# {DATE_LABEL} 图库追加报告", "",
        f"- 生成时间：{CREATED}",
        f"- 审核决策总数：{len(decisions)}",
        f"- 本次新增 manifest 行：{len(added)}（跳过已存在 {skipped}）",
        f"- 决策分布：{' · '.join(f'{k} {v}' for k, v in total.most_common())}",
        f"- 等级分布：{' · '.join(f'{k} {v}' for k, v in grade.most_common())}",
        f"- 新增身份观察：{new_obs}",
        f"- 涉及 Ear ID：{len(ids_new)} → {', '.join(ids_new)}",
        "",
        "## 每个身份", "",
        "| Ear ID | ok(A) | seg_bad(B) | 有干扰 | 丢弃 | 入库(approved) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for ear in ids_new:
        c = per_ear[ear]
        lines.append(f"| {ear} | {c['ok']} | {c['seg_bad']} | {c['interference']} | {c['discard']} | "
                     f"{c['ok'] + c['seg_bad']} |")
    lines += [
        "",
        "## 说明", "",
        f"- 只追加 {DATE_LABEL} 行，历史日期行未修改。",
        "- A 级生成正式二值 Mask；B 级只保留原图裁剪，Mask 不生成。",
        f"- 有干扰/丢弃样本隔离到 source_archive/stage3_segmentation_{DATE_LABEL}/quarantine/，不计入 approved。",
        "- 分割使用 COCO yolov8s-seg（未在牛舍微调），B 级占比是分割质量的主要指示。",
        "- 跨日期同编号不自动合并，cow_id 保持空，身份以 (日期, Ear ID) 观察为单位。", "",
    ]
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(lines), encoding="utf-8")

    print(f"新增行 {len(added)}，跳过 {skipped}，新增 observation {new_obs}")
    print(f"决策：{dict(total)}")
    print(f"图库总行数：{len(manifest)}")
    print(f"报告：{REPORT}")


if __name__ == "__main__":
    main()
