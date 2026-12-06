"""配置与路径解析单元测试。"""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from cow_reid.config import (  # noqa: E402
    ConfigError,
    dataset_videos,
    find_project_root,
    load_config,
    load_dotenv,
)

_ENV_KEYS = ("COW_REID_DATA_ROOT", "COW_REID_MODEL_ROOT", "COW_VIDEO_ROOT",
             "COW_REID_DEVICE", "COW_REID_SEED")


class EnvGuard(unittest.TestCase):
    """隔离环境变量，避免测试之间相互污染。"""

    def setUp(self) -> None:
        self._saved = {k: os.environ.get(k) for k in _ENV_KEYS}
        for k in _ENV_KEYS:
            os.environ.pop(k, None)

    def tearDown(self) -> None:
        for k, v in self._saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


class TestProjectRoot(unittest.TestCase):
    def test_find_project_root(self) -> None:
        self.assertEqual(find_project_root(PROJECT_ROOT / "src" / "cow_reid"), PROJECT_ROOT)

    def test_find_project_root_from_file(self) -> None:
        self.assertEqual(find_project_root(PROJECT_ROOT / "README.md"), PROJECT_ROOT)

    def test_missing_root_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ConfigError):
                find_project_root(tmp)


class TestProjectConfig(EnvGuard):
    def setUp(self) -> None:
        super().setUp()
        self.cfg = load_config("configs/core/project.yaml", project_root=PROJECT_ROOT)

    def test_paths_resolved(self) -> None:
        self.assertEqual(self.cfg.project_root, PROJECT_ROOT)
        self.assertEqual(self.cfg.data_root, (PROJECT_ROOT / "data").resolve())
        self.assertEqual(self.cfg.model_root, (PROJECT_ROOT / "models").resolve())
        self.assertEqual(self.cfg.path("paths.outputs"), (PROJECT_ROOT / "outputs").resolve())

    def test_scalar_types(self) -> None:
        self.assertEqual(self.cfg.get_int("runtime.num_workers"), 8)
        self.assertEqual(self.cfg.get_int("runtime.device"), 1)
        self.assertEqual(self.cfg.get_int("project.seed"), 42)

    def test_missing_key_raises(self) -> None:
        with self.assertRaises(ConfigError):
            self.cfg.get("runtime.not_exist")
        self.assertEqual(self.cfg.get("runtime.not_exist", "fallback"), "fallback")

    def test_overrides(self) -> None:
        cfg = load_config(
            "configs/core/project.yaml",
            project_root=PROJECT_ROOT,
            overrides={"runtime.device": 0, "project.seed": 7},
        )
        self.assertEqual(cfg.get_int("runtime.device"), 0)
        self.assertEqual(cfg.get_int("project.seed"), 7)


class TestEnvOverride(EnvGuard):
    def test_data_root_override(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            os.environ["COW_REID_DATA_ROOT"] = tmp
            cfg = load_config("configs/core/project.yaml", project_root=PROJECT_ROOT)
            self.assertEqual(cfg.data_root, Path(tmp).resolve())

    def test_device_override(self) -> None:
        os.environ["COW_REID_DEVICE"] = "0"
        cfg = load_config("configs/core/project.yaml", project_root=PROJECT_ROOT)
        self.assertEqual(cfg.get_int("runtime.device"), 0)

    def test_seed_override(self) -> None:
        os.environ["COW_REID_SEED"] = "123"
        cfg = load_config("configs/core/project.yaml", project_root=PROJECT_ROOT)
        self.assertEqual(cfg.get_int("project.seed"), 123)


class TestDatasetConfig(EnvGuard):
    def test_video_path_requires_video_root(self) -> None:
        """未配置 COW_VIDEO_ROOT 时，仅在访问视频路径时报错。"""
        os.environ["COW_VIDEO_ROOT"] = ""
        cfg = load_config("configs/datasets/cows_2026.yaml", project_root=PROJECT_ROOT)
        self.assertIsNone(cfg.video_root)
        self.assertEqual(cfg.get("splits.train"), ["9_25", "9_26", "9_27", "9_28"])
        with self.assertRaises(ConfigError) as ctx:
            cfg.video_path("9_25.mp4")
        self.assertIn("COW_VIDEO_ROOT", str(ctx.exception))

    def test_videos_and_splits(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            os.environ["COW_VIDEO_ROOT"] = tmp
            cfg = load_config("configs/datasets/cows_2026.yaml", project_root=PROJECT_ROOT)

            self.assertEqual(cfg.get("splits.train"), ["9_25", "9_26", "9_27", "9_28"])
            self.assertEqual(cfg.get("splits.val"), ["9_29"])
            self.assertEqual(cfg.get("splits.test"), ["11_2", "11_3"])

            videos = dataset_videos(cfg)
            self.assertEqual(len(videos), 7)
            first = next(v for v in videos if v["name"] == "9_25")
            self.assertEqual(first["path"], (Path(tmp) / "9_25.mp4").resolve())
            self.assertEqual(first["split"], "train")
            self.assertEqual(first["frames"], 85476)


class TestDatasetCompleteness(EnvGuard):
    """cows_2026.yaml 必须完整承载归档配置中的视频元数据与划分。"""

    VIDEO_NAMES = ["9_25", "9_26", "9_27", "9_28", "9_29", "11_2", "11_3"]

    def setUp(self) -> None:
        super().setUp()
        self.cfg = load_config("configs/datasets/cows_2026.yaml", project_root=PROJECT_ROOT)

    def test_all_seven_videos_present(self) -> None:
        self.assertEqual(list(self.cfg.get("videos").keys()), self.VIDEO_NAMES)

    def test_each_video_has_required_metadata(self) -> None:
        for name, meta in self.cfg.get("videos").items():
            with self.subTest(video=name):
                self.assertTrue(meta["file"].endswith(".mp4"))
                self.assertGreater(int(meta["frames"]), 0)
                self.assertGreater(float(meta["duration_s"]), 0)
                self.assertIn(meta["split"], ("train", "val", "test"))

    def test_split_consistency(self) -> None:
        split_of = {}
        for split, names in self.cfg.get("splits").items():
            for n in names:
                split_of[n] = split
        self.assertEqual(set(split_of), set(self.VIDEO_NAMES))
        for name, meta in self.cfg.get("videos").items():
            self.assertEqual(meta["split"], split_of[name])

    def test_resolution_fps_sampling(self) -> None:
        self.assertEqual(self.cfg.get("resolution"), [2560, 1440])
        self.assertEqual(self.cfg.get_int("fps"), 25)
        self.assertEqual(self.cfg.get_int("sampling.track_fps"), 5)
        self.assertEqual(self.cfg.get_int("sampling.track_stride"), 5)
        self.assertEqual(self.cfg.get_int("sampling.eartag_stride"), 10)


class TestModelConfig(EnvGuard):
    def test_weights_path_is_project_relative(self) -> None:
        cfg = load_config("configs/models/cow_det.yaml", project_root=PROJECT_ROOT)
        self.assertEqual(
            cfg.path("weights"),
            (PROJECT_ROOT / "models" / "detector" / "cow_yolov8s.pt").resolve(),
        )
        self.assertEqual(len(cfg.get("sha256")), 64)


class TestDotenv(unittest.TestCase):
    def setUp(self) -> None:
        self._saved = os.environ.get("COW_REID_DATA_ROOT")
        os.environ.pop("COW_REID_DATA_ROOT", None)

    def tearDown(self) -> None:
        if self._saved is None:
            os.environ.pop("COW_REID_DATA_ROOT", None)
        else:
            os.environ["COW_REID_DATA_ROOT"] = self._saved

    def test_parse_dotenv(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / ".env"
            p.write_text(
                "# comment\n\nCOW_VIDEO_ROOT='/videos/dir'\nCOW_REID_DEVICE=0\n",
                encoding="utf-8",
            )
            values = load_dotenv(p)
            self.assertEqual(values["COW_VIDEO_ROOT"], "/videos/dir")
            self.assertEqual(values["COW_REID_DEVICE"], "0")

    def test_dotenv_is_used_by_loader(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "configs" / "core").mkdir(parents=True)
            (root / "src").mkdir()
            (root / "configs" / "core" / "project.yaml").write_text(
                "paths:\n  data: ${DATA_ROOT}\n", encoding="utf-8"
            )
            data_dir = root / "mydata"
            (root / ".env").write_text(f"COW_REID_DATA_ROOT={data_dir}\n", encoding="utf-8")

            cfg = load_config("configs/core/project.yaml", project_root=root)
            self.assertEqual(cfg.data_root, data_dir.resolve())


if __name__ == "__main__":
    unittest.main(verbosity=2)
