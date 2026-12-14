"""Identity registry loader for cow Ear ID.

Source of truth (default):
    <COW_EAR_TAG_PROJECT_ROOT>/ear_id_candidates/shared/identity_registry.csv

Priority of resolution (P2-5 de-hardcode):
    1. 显式传入的 path 参数（测试或脚本直接传路径）
    2. 环境变量 COW_EAR_TAG_PROJECT_ROOT / COW_EAR_TAG_REGISTRY_PATH
    3. 配置加载 cow_reid.config.load_config() → paths.ear_tag_registry
    4. 最后兜底：历史硬编码默认路径

CSV is UTF-8 with BOM (utf-8-sig), columns:
    ear_id,date,identity_status,...,merged_into,merged_from,...,review_decision

Every exported function is called by scripts or unit tests; signatures pinned at call sites.
"""
from __future__ import annotations

import csv
import os
from pathlib import Path
from typing import Optional


# --------------------------------------------------------------------------
# Default fallback — kept for backward compat (P2-5 will resolve via config)
# --------------------------------------------------------------------------
_HARDCODED_FALLBACK = Path(
    "/data1/cow_multiview_new/cow_ear_tag_detection/ear_id_candidates"
    "/shared/identity_registry.csv"
)

# Identity status values treated as "confirmed" for downstream use.
_CONFIRMED_STATUSES = frozenset({"confirmed", "auto_confirmed"})


def _resolve_path(path: Optional[Path | str]) -> Path:
    """Resolve registry path with P2-5 priority chain."""
    if path is not None:
        return Path(path)
    # 1. Dedicated env var for the registry file
    registry_env = os.environ.get("COW_EAR_TAG_REGISTRY_PATH", "").strip()
    if registry_env:
        return Path(registry_env)
    # 2. Project root env var + standard subpath
    project_env = os.environ.get("COW_EAR_TAG_PROJECT_ROOT", "").strip()
    if project_env:
        return Path(project_env) / "ear_id_candidates" / "shared" / "identity_registry.csv"
    # 3. Try config-based resolution (graceful fallback if config missing)
    try:
        from cow_reid.utils.config import load_config  # noqa: PLC0415  — lazy import to avoid cycle

        cfg = load_config()
        registry_str = cfg.get("paths.ear_tag_registry", None)
        if registry_str:
            return Path(registry_str)
    except Exception:
        pass  # config not loadable or key missing — fall through
    # 4. Hardcoded legacy fallback
    return _HARDCODED_FALLBACK


def load_identity_registry(path: Optional[Path | str] = None) -> list[dict]:
    """Read full identity registry as list of row-dicts.

    Every dict preserves CSV column names exactly as they appear in the file,
    so callers can do ``reg[row["ear_id"], row["date"]] = row`` directly.
    """
    p = _resolve_path(path)
    with p.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        return [dict(row) for row in reader]


def get_confirmed_ids(
    date: str, path: Optional[Path | str] = None
) -> list[str]:
    """Return all Ear IDs whose identity_status is confirmed/auto_confirmed
    for the given date (e.g. "9_25", "9_26").
    """
    rows = load_identity_registry(path)
    return [
        row["ear_id"]
        for row in rows
        if row.get("date") == date
        and row.get("identity_status") in _CONFIRMED_STATUSES
    ]


def get_identity(
    ear_id: str, date: str, path: Optional[Path | str] = None
) -> Optional[dict]:
    """Return registry row for a single (ear_id, date) pair, or None."""
    rows = load_identity_registry(path)
    for row in rows:
        if row.get("ear_id") == ear_id and row.get("date") == date:
            return row
    return None
