"""模型注册表一致性测试。"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from cow_reid.utils.config import load_config  # noqa: E402
from cow_reid.data.manifest import sha256_file  # noqa: E402

REGISTRY_PATH = PROJECT_ROOT / "models" / "registry.yaml"
CONFIG_PAIRS = [
    ("configs/models/eartag_det.yaml", "eartag_det_yolov8n"),
    ("configs/models/cow_det.yaml", "cow_det_yolov8s"),
]


class TestRegistry(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not REGISTRY_PATH.is_file():
            raise unittest.SkipTest(f"注册表不存在: {REGISTRY_PATH}")
        cls.registry = yaml.safe_load(REGISTRY_PATH.read_text(encoding="utf-8"))
        cls.models = {m["name"]: m for m in cls.registry["models"]}

    def test_schema(self) -> None:
        self.assertEqual(self.registry["schema_version"], 1)
        self.assertIn(self.registry["path_base"], ("models/", ""))
        self.assertEqual(len(self.registry["generator_sha256"]), 64)
        required = {n for _, n in CONFIG_PAIRS} | {"reid_multiview_legacy"}
        self.assertTrue(required.issubset(set(self.models)),
                        f"注册表缺少必须条目: {required - set(self.models)}")

    def test_required_fields(self) -> None:
        required = {"name", "task", "purpose", "status", "path", "sha256", "size_bytes",
                    "framework", "architecture", "license", "training", "metrics",
                    "usage", "source", "acquisition"}
        for name, m in self.models.items():
            with self.subTest(model=name):
                self.assertTrue(required.issubset(m), f"{name} 缺少字段: {required - set(m)}")
                self.assertIn(m["status"], self.registry["status_values"])
                self.assertEqual(len(m["sha256"]), 64)

    @staticmethod
    def _resolve_model_path(project_root: Path, model_path: str) -> Path:
        """尝试 PROJECT_ROOT/"models"/path 和 PROJECT_ROOT/path 两种解析。"""
        p = Path(model_path)
        if not p.is_absolute():
            cand1 = project_root / "models" / p
            cand2 = project_root / p
            if cand1.is_file():
                return cand1
            return cand2  # 即使不存在也返回候选 2，让 is_file() 报错
        return p

    def test_paths_relative_and_exist(self) -> None:
        for name, m in self.models.items():
            with self.subTest(model=name):
                p = Path(m["path"])
                self.assertFalse(p.is_absolute(), f"{name} path 必须是相对路径")
                resolved = self._resolve_model_path(PROJECT_ROOT, m["path"])
                self.assertTrue(resolved.is_file(), f"{name} 文件缺失（已尝试 models/ 和项目根）")

    def test_hash_size_and_copy_consistency(self) -> None:
        for name, m in self.models.items():
            with self.subTest(model=name):
                p = self._resolve_model_path(PROJECT_ROOT, m["path"])
                self.assertEqual(p.stat().st_size, m["size_bytes"])
                digest = sha256_file(p)
                self.assertEqual(digest, m["sha256"], f"{name} SHA256 不匹配")
                self.assertEqual(m["sha256"], m["source"]["sha256_before_copy"])
                self.assertEqual(m["sha256"], m["source"]["sha256_after_copy"])

    def test_status_semantics(self) -> None:
        self.assertEqual(self.models["eartag_det_yolov8n"]["status"], "baseline")
        self.assertEqual(self.models["cow_det_yolov8s"]["status"], "candidate")
        self.assertEqual(self.models["reid_multiview_legacy"]["status"], "legacy_reference")
        self.assertIn("禁止", self.models["reid_multiview_legacy"]["usage"])
        self.assertEqual(self.models["reid_multiview_legacy"]["metrics"], [])

    def test_unverified_fields_marked(self) -> None:
        for name, m in self.models.items():
            with self.subTest(model=name):
                self.assertIn(m["license"]["verified"], (True, False))
                self.assertIn(m["training"]["verified"], ("not_verified", True))
                self.assertIsInstance(m["training"]["args"], (dict, str))

    def test_config_matches_registry(self) -> None:
        for cfg_path, reg_name in CONFIG_PAIRS:
            with self.subTest(config=cfg_path):
                cfg = load_config(cfg_path)
                self.assertEqual(cfg.get("sha256"), self.models[reg_name]["sha256"])
                self.assertEqual(cfg.path("weights").name,
                                 Path(self.models[reg_name]["path"]).name)

    def test_only_provenance_may_be_absolute(self) -> None:
        for name, m in self.models.items():
            with self.subTest(model=name):
                self.assertFalse(Path(m["path"]).is_absolute())
                origin = m["source"]["origin_path"]
                self.assertTrue(Path(origin).is_absolute(), "来源路径应可追溯")


if __name__ == "__main__":
    unittest.main(verbosity=2)
