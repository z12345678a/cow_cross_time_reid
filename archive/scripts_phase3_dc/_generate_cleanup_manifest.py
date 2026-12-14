#!/usr/bin/env python3
"""Phase 4 cleanup — generate reports/deletion_manifest.csv.

Reads classification rules, probes each item for existence / size, records
action / depends_on / backup_dest. Pure read-only (no mv yet).
"""
from __future__ import annotations

import csv
import os
import subprocess
from pathlib import Path

ROOT = Path("/data1/cow_multiview_new/cow_cross_time_reid")

# ---------------------------------------------------------------------------
# Item lists (relative paths from ROOT)
# ---------------------------------------------------------------------------

# CLASS D — Delete/archive (never worked or 100% superseded)
CLASS_D = [
    # scripts (存根 / 一次性脚本 / v1/v0 被取代)
    ("scripts/m0_02_check_frames.py", "file", "scripts",
     "DEPRECATED 存根; docstring says replaced by scripts/03_check_dataset.py",
     None, "archive/disputed_scripts/"),
    ("scripts/m0_03_select_cow_annotation.py", "file", "scripts",
     "DEPRECATED 存根; replaced by scripts/04_select_annotation.py",
     None, "archive/disputed_scripts/"),
    ("scripts/m0_04_build_annotation_panel.py", "file", "scripts",
     "DEPRECATED 存根; merged into scripts/04_select_annotation.py --preview",
     None, "archive/disputed_scripts/"),
    ("scripts/m0_25_build_identity_registry_v1.py", "file", "scripts",
     "Superseded by current annotations/identity_registry.csv",
     None, "archive/disputed_scripts/"),
    ("scripts/m0_26_build_identity_bank_v0.py", "file", "scripts",
     "Superseded by current data/identity_gallery/",
     None, "archive/disputed_scripts/"),
    ("scripts/00_reorganize_project.py", "file", "scripts",
     "One-shot migration; project is already reorganized",
     None, "archive/disputed_scripts/"),
    ("scripts/02_archive_models.py", "file", "scripts",
     "One-shot; produced models/registry.yaml, done",
     None, "archive/disputed_scripts/"),
    # tests
    ("tests/test_yolo_labels.py", "file", "tests",
     "git fsck confirms cow_reid.datasets.yolo_labels NEVER existed; test is untracked",
     None, "archive/disputed_tests/"),
    # configs
    ("configs/ear_tag_source.yaml", "file", "configs",
     "OLD config with hard-coded absolute paths; replaced by configs/core/project.yaml",
     None, "archive/disputed_configs/"),
    ("configs/detect_eartag.yaml", "file", "configs",
     "OLD eartag detector config; replaced by configs/models/eartag_det.yaml",
     None, "archive/disputed_configs/"),
]

# CLASS C — Archive (historical pipeline scripts)
CLASS_C = [
    # m0_* scripts EXCEPT m0_02/m0_03/m0_04/m0_25/m0_26 (already D)
    ("scripts/m0_01_eartag_test_audit.py", "file", "scripts",
     "Historical M0-1 eartag audit; pipeline superseded by v2",
     "scripts/m0_01 depends on configs/detect_eartag.yaml (also archived)",
     "archive/disputed_scripts/"),
    ("scripts/m0_05_prepare_annotation.py", "file", "scripts",
     "Historical M0-2 annotation prep; pipeline superseded by 04_select_annotation.py",
     None, "archive/disputed_scripts/"),
    ("scripts/m0_06_check_yolo_labels.py", "file", "scripts",
     "Historical M0-2 label check; test_yolo_labels.py also archived as broken",
     None, "archive/disputed_scripts/"),
    ("scripts/m0_07_import_ear_identity.py", "file", "scripts",
     "Historical M0-3 ear identity import; replaced by v2 ear_tag_registry",
     None, "archive/disputed_scripts/"),
    ("scripts/m0_08_extract_anchor_frames.py", "file", "scripts",
     "Historical M0-4 anchor extraction; v2 pipeline supersedes",
     None, "archive/disputed_scripts/"),
    ("scripts/m0_09_audit_cow_detector.py", "file", "scripts",
     "Historical M0-5 cow detector audit; standalone diagnostics",
     None, "archive/disputed_scripts/"),
    ("scripts/m0_10_audit_segmentation.py", "file", "scripts",
     "Historical M0-6 seg audit; outputs archived",
     None, "archive/disputed_scripts/"),
    ("scripts/m0_11_mask_quality_audit.py", "file", "scripts",
     "Historical M0-7 mask quality audit",
     None, "archive/disputed_scripts/"),
    ("scripts/m0_12_associate_ear_mask.py", "file", "scripts",
     "Historical M0-8 ear-mask association",
     None, "archive/disputed_scripts/"),
    ("scripts/m0_13_manual_review.py", "file", "scripts",
     "Historical M0-9 manual review (interactive)",
     None, "archive/disputed_scripts/"),
    ("scripts/m0_14_tracking_pilot.py", "file", "scripts",
     "Historical M0-10 tracking pilot; abandoned experiment",
     None, "archive/disputed_scripts/"),
    ("scripts/m0_15_tracker_compare.py", "file", "scripts",
     "Historical tracker comparison",
     None, "archive/disputed_scripts/"),
    ("scripts/m0_16_identity_track_binding.py", "file", "scripts",
     "Historical track→identity binding; superseded by m1_3_phase_c*",
     None, "archive/disputed_scripts/"),
    ("scripts/m0_17_appearance_samples.py", "file", "scripts",
     "Historical appearance sample gathering",
     None, "archive/disputed_scripts/"),
    ("scripts/m0_18_manual_sample_review_prep.py", "file", "scripts",
     "Historical review prep",
     None, "archive/disputed_scripts/"),
    ("scripts/m0_19_review_assistant.py", "file", "scripts",
     "Historical interactive review assistant",
     None, "archive/disputed_scripts/"),
    ("scripts/m0_20_seg_10image_compare.py", "file", "scripts",
     "Historical small-scale seg comparison",
     None, "archive/disputed_scripts/"),
    ("scripts/m0_21_export_coco_masks_yoloseg.py", "file", "scripts",
     "Historical mask export utility",
     None, "archive/disputed_scripts/"),
    ("scripts/m0_22_build_seg_review_materials.py", "file", "scripts",
     "Historical seg review material builder",
     None, "archive/disputed_scripts/"),
    ("scripts/m0_23_build_m1_2_review_materials.py", "file", "scripts",
     "Historical M1-2 review material builder",
     None, "archive/disputed_scripts/"),
    ("scripts/m0_24_fill_m1_2_review.py", "file", "scripts",
     "Historical M1-2 review filler",
     None, "archive/disputed_scripts/"),
    # m1_3_* scripts (7)
    ("scripts/m1_3_step1_ear_tag_evidence_audit.py", "file", "scripts",
     "Historical M1-3 step1 ear-tag evidence audit; outputs archived",
     None, "archive/disputed_scripts/"),
    ("scripts/m1_3_phase_b_cow_segmentation.py", "file", "scripts",
     "Historical M1-3 phase B segmentation; outputs archived",
     None, "archive/disputed_scripts/"),
    ("scripts/m1_3_phase_c_binding.py", "file", "scripts",
     "Historical M1-3 phase C binding (v1); superseded by phase_c2/c3",
     None, "archive/disputed_scripts/"),
    ("scripts/m1_3_phase_c2_head_aware_binding.py", "file", "scripts",
     "Historical M1-3 phase C2 head-aware binding",
     None, "archive/disputed_scripts/"),
    ("scripts/m1_3_phase_c3_head_endpoint_binding.py", "file", "scripts",
     "Historical M1-3 phase C3 head-endpoint binding",
     None, "archive/disputed_scripts/"),
    ("scripts/m1_3_phase_d_visual_database.py", "file", "scripts",
     "Historical M1-3 phase D visual database builder",
     None, "archive/disputed_scripts/"),
    ("scripts/m1_3_expand_925_gallery.py", "file", "scripts",
     "Historical 9/25 gallery expansion; outputs archived",
     None, "archive/disputed_scripts/"),
    # misc 01/03–07 scripts + 00_check_*
    ("scripts/00_check_config.py", "file", "scripts",
     "Historical pre-flight config checker",
     None, "archive/disputed_scripts/"),
    ("scripts/00_check_env.py", "file", "scripts",
     "Historical pre-flight env checker",
     None, "archive/disputed_scripts/"),
    ("scripts/01_import_frames.py", "file", "scripts",
     "Historical frame importer; one-shot",
     None, "archive/disputed_scripts/"),
    ("scripts/03_check_dataset.py", "file", "scripts",
     "Historical dataset checker",
     None, "archive/disputed_scripts/"),
    ("scripts/04_select_annotation.py", "file", "scripts",
     "Historical annotation selector",
     None, "archive/disputed_scripts/"),
    ("scripts/05_build_annotation_workspace.py", "file", "scripts",
     "Historical annotation workspace builder",
     None, "archive/disputed_scripts/"),
    ("scripts/06_check_annotation.py", "file", "scripts",
     "Historical annotation checker",
     None, "archive/disputed_scripts/"),
    ("scripts/07_audit_image_quality.py", "file", "scripts",
     "Historical image quality audit script",
     None, "archive/disputed_scripts/"),
    # audit / stats scripts
    ("scripts/v2_gallery_stats.py", "file", "scripts",
     "Historical gallery stats script",
     None, "archive/disputed_scripts/"),
    ("scripts/audit_v2_data_assets.py", "file", "scripts",
     "Historical v2 data asset auditor",
     None, "archive/disputed_scripts/"),
]

# Special case: configs/project.yaml — diff vs core/project.yaml DIFFERS
# Action = keep per rule "if different, note and don't touch"
SPECIAL_KEEPS = [
    ("configs/project.yaml", "file", "configs",
     "Diff vs configs/core/project.yaml DIFFERS (exit=1); uses relative paths vs ${ROOT} vars. Keep both.",
     "configs/project.yaml != configs/core/project.yaml", None),
]

# OUTPUTS — archive ONLY if they look like historical M0 pipeline outputs
# (safety: do NOT touch outputs/01_segmentation, 02_bindings, 03_visual_database,
#  outputs/formal_update_20261210T200850/, outputs/stage3_seg_review/)
CLASS_C_OUTPUTS = [
    ("outputs/toy_baseline", "dir", "outputs",
     "Historical toy baseline experiment; superseded by 09_reid_baseline + v2 pipeline",
     None, "archive/disputed_scripts/"),  # archive dirs alongside scripts
    ("outputs/09_reid_baseline", "dir", "outputs",
     "Historical REID baseline (tensorboard + checkpoint); superseded by v2 pipeline",
     None, "archive/disputed_scripts/"),
]


def get_size(path: Path, kind: str) -> int:
    """Return size in bytes for file or dir."""
    if not path.exists():
        return 0
    if kind == "file":
        return path.stat().st_size
    # dir — recursive total
    total = 0
    for p in path.rglob("*"):
        if p.is_file():
            try:
                total += p.stat().st_size
            except OSError:
                pass
    return total


def has_diff(p1: Path, p2: Path) -> bool:
    if not p1.exists() or not p2.exists():
        return True
    return subprocess.call(["diff", "-q", str(p1), str(p2)],
                           stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL) != 0


def build_rows():
    rows = []

    # Special keeps first
    for rel, kind, class_, reason, depends_on, backup_dest in SPECIAL_KEEPS:
        p = ROOT / rel
        exists = p.exists()
        rows.append({
            "path": rel,
            "size_bytes": get_size(p, kind) if exists else 0,
            "kind": kind,
            "class": "KEEP_DIFFERS",
            "reason": reason,
            "action": "keep",
            "depends_on": depends_on or "",
            "backup_dest": "",
            "_exists": exists,
        })

    # Class D
    for rel, kind, class_, reason, depends_on, backup_dest in CLASS_D:
        p = ROOT / rel
        exists = p.exists()
        rows.append({
            "path": rel,
            "size_bytes": get_size(p, kind) if exists else 0,
            "kind": kind,
            "class": "D",
            "reason": reason,
            "action": "archive" if exists else "missing",
            "depends_on": depends_on or "",
            "backup_dest": backup_dest or "",
            "_exists": exists,
        })

    # Class C scripts
    for rel, kind, class_, reason, depends_on, backup_dest in CLASS_C:
        p = ROOT / rel
        exists = p.exists()
        rows.append({
            "path": rel,
            "size_bytes": get_size(p, kind) if exists else 0,
            "kind": kind,
            "class": "C",
            "reason": reason,
            "action": "archive" if exists else "missing",
            "depends_on": depends_on or "",
            "backup_dest": backup_dest or "",
            "_exists": exists,
        })

    # Class C outputs
    for rel, kind, class_, reason, depends_on, backup_dest in CLASS_C_OUTPUTS:
        p = ROOT / rel
        exists = p.exists()
        rows.append({
            "path": rel,
            "size_bytes": get_size(p, kind) if exists else 0,
            "kind": kind,
            "class": "C",
            "reason": reason,
            "action": "archive" if exists else "missing",
            "depends_on": depends_on or "",
            "backup_dest": backup_dest or "",
            "_exists": exists,
        })

    return rows


def main():
    rows = build_rows()

    reports_dir = ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    out_csv = reports_dir / "deletion_manifest.csv"

    fields = ["path", "size_bytes", "kind", "class", "reason",
              "action", "depends_on", "backup_dest"]
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(fields)
        for r in rows:
            w.writerow([r[k] for k in fields])

    # Summary
    archived = [r for r in rows if r["action"] == "archive"]
    kept = [r for r in rows if r["action"] == "keep"]
    missing = [r for r in rows if r["action"] == "missing"]
    total_bytes = sum(r["size_bytes"] for r in archived)

    print(f"Manifest written: {out_csv}")
    print(f"  Entries total : {len(rows)}")
    print(f"  Will archive  : {len(archived)} ({total_bytes:,} bytes)")
    print(f"  Keep          : {len(kept)}")
    print(f"  Missing       : {len(missing)}")
    if missing:
        for r in missing:
            print(f"    MISSING: {r['path']}")


if __name__ == "__main__":
    main()
