#!/usr/bin/env python3
"""Phase 4 cleanup — execute archival moves from deletion_manifest.csv.

Reads reports/deletion_manifest.csv, for every row where action=='archive'
does `mv <path> <backup_dest>/` (preserving basename). Never deletes.
"""
from __future__ import annotations

import csv
import shutil
import sys
from pathlib import Path

ROOT = Path("/data1/cow_multiview_new/cow_cross_time_reid")
MANIFEST = ROOT / "reports" / "deletion_manifest.csv"


def main():
    with open(MANIFEST, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    moved = 0
    skipped = 0
    failed = 0

    for r in rows:
        if r["action"] != "archive":
            continue
        src = ROOT / r["path"]
        dest_dir = ROOT / r["backup_dest"]
        if not src.exists():
            print(f"  SKIP missing: {r['path']}")
            skipped += 1
            continue
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / src.name
        if dest.exists():
            print(f"  SKIP (dest exists): {dest}")
            skipped += 1
            continue
        try:
            shutil.move(str(src), str(dest))
            moved += 1
            kind = "dir" if src.is_dir() else "file"
            print(f"  mv  [{kind}] {r['path']} -> {r['backup_dest']}{src.name}/")
        except Exception as e:
            print(f"  FAIL {r['path']}: {e}", file=sys.stderr)
            failed += 1

    print(f"\nDone: {moved} moved, {skipped} skipped, {failed} failed.")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
