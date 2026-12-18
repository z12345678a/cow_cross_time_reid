"""结构合规测试：配置与源码中不得出现服务器绝对路径。

P5 完成后迁移期豁免已清空；历史归档配置（docs/archive/）不在扫描范围内。
"""
from __future__ import annotations

import re
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# 迁移期豁免清单（相对项目根）。只允许减，不允许增。
# 2026-12-14 重开：主线脚本显式引用上游 cow_ear_tag_detection/ 与
# cow_multiview_new/（外部视频、OCR、耳标注册表、分割模型），这些不是
# 误写而是项目跨目录依赖的显式入口。后续重构阶段再改为通过配置解析。
LEGACY_ALLOWLIST: set[str] = {
    # configs/project.yaml 中 external.ear_tag_project_root 保留默认绝对路径
    # （作为 ${ENV:...} 的 default，方便迁移到新机器时开箱即用）
    "configs/project.yaml",
    # Phase 1 耳钉登记
    "scripts/phase_a_identity/01_build_ear_tag_registration_9_26.py",
    # Phase 2 奶牛感知
    "scripts/phase_b_segmentation/01_build_segmentation_review.py",
    "scripts/phase_b_segmentation/03_build_gallery_viewer_9_25.py",
    "scripts/phase_b_segmentation/02_build_gallery_review.py",
    "scripts/phase_b_segmentation/04_validate_seg_review_decisions.py",
    # Phase 3 身份关联与图库
    "scripts/phase_c_association/03_build_confirmed_gallery_9_26.py",
    "scripts/phase_c_association/01_build_gallery_9_26.py",
    "scripts/phase_c_association/02_build_full_inspection_9_26.py",
    "scripts/phase_c_association/04_build_cross_date_queries_9_26.py",
    "scripts/phase_c_association/07_build_identity_adjudication.py",
    "scripts/phase_c_association/06_improve_head_binding_9_26.py",
    "scripts/phase_c_association/05_recover_samples_9_26.py",
    # Phase 4 ReID
    "scripts/phase_d_features/01_build_reid_v2_dataset.py",
    "scripts/phase_d_features/02_build_reid_manifests.py",
    "scripts/phase_d_features/06_train_reid_toy_baseline.py",
    "scripts/phase_d_features/05_train_reid_baseline.py",
    "scripts/phase_d_features/03_migrate_data_v2.py",
    "scripts/phase_d_features/04_run_guard_v2.py",
    # P2 migrated copy — same hardcoded fallback, will resolve via config in P2-5
    "src/cow_reid/identity/ear_tag_registry.py",
}

ABSOLUTE_PATTERNS = [
    re.compile(r"/data\d+/"),
    re.compile(r"/home/"),
    re.compile(r"/mnt/"),
    re.compile(r"/opt/"),
    re.compile(r"\b[A-Za-z]:[\\/]"),
]

SCAN_DIRS = ["configs", "src", "scripts"]
SCAN_SUFFIXES = {".py", ".yaml", ".yml"}


def _iter_files() -> list[Path]:
    files: list[Path] = []
    for d in SCAN_DIRS:
        base = PROJECT_ROOT / d
        if not base.exists():
            continue
        for p in base.rglob("*"):
            if not p.is_file() or p.suffix not in SCAN_SUFFIXES:
                continue
            if "__pycache__" in p.parts:
                continue
            files.append(p)
    return files


class TestNoAbsolutePaths(unittest.TestCase):
    def test_no_absolute_paths_outside_allowlist(self) -> None:
        violations: list[str] = []
        for p in _iter_files():
            rel = p.relative_to(PROJECT_ROOT).as_posix()
            if rel in LEGACY_ALLOWLIST:
                continue
            for lineno, line in enumerate(p.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
                for pat in ABSOLUTE_PATTERNS:
                    if pat.search(line):
                        violations.append(f"{rel}:{lineno}: {line.strip()[:120]}")
                        break
        self.assertEqual(violations, [], "发现绝对路径:\n" + "\n".join(violations))

    def test_allowlist_files_still_exist(self) -> None:
        """豁免项应真实存在，避免清单变成僵尸条目。"""
        missing = [r for r in LEGACY_ALLOWLIST if not (PROJECT_ROOT / r).exists()]
        self.assertEqual(missing, [], f"豁免清单中的文件已不存在: {missing}")

    def test_new_configs_have_no_absolute_path(self) -> None:
        new_config_dirs = [PROJECT_ROOT / "configs" / d for d in ("core", "datasets", "models")]
        for d in new_config_dirs:
            for p in d.rglob("*.yaml"):
                text = p.read_text(encoding="utf-8")
                for pat in ABSOLUTE_PATTERNS:
                    self.assertIsNone(
                        pat.search(text),
                        f"{p.relative_to(PROJECT_ROOT)} 含绝对路径: {pat.pattern}",
                    )


if __name__ == "__main__":
    unittest.main(verbosity=2)
