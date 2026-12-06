"""文档链接有效性测试。

校验项目文档中的相对链接均指向真实文件，避免文档地图失效。
"""
from __future__ import annotations

import re
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

LINK_RE = re.compile(r"\[[^\]]*\]\(([^)]+)\)")
SKIP_PREFIX = ("http://", "https://", "mailto:", "tel:", "#")


def doc_files() -> list[Path]:
    files = [PROJECT_ROOT / "README.md"]
    for pattern in ("docs/**/*.md", "reports/*.md", "data/annotations/**/README*.md"):
        files.extend(p for p in PROJECT_ROOT.glob(pattern) if ".pytest_cache" not in p.parts)
    return sorted({p for p in files if p.is_file()})


class TestDocLinks(unittest.TestCase):
    def test_relative_links_resolve(self) -> None:
        broken: list[str] = []
        for doc in doc_files():
            text = doc.read_text(encoding="utf-8")
            for raw in LINK_RE.findall(text):
                link = raw.strip()
                if link.startswith(SKIP_PREFIX):
                    continue
                target_part = link.split("#", 1)[0]
                if not target_part:
                    continue
                target = (doc.parent / target_part).resolve()
                if not target.exists():
                    broken.append(f"{doc.relative_to(PROJECT_ROOT)} -> {link}")
        self.assertEqual(broken, [], "存在失效链接:\n" + "\n".join(broken))

    def test_doc_map_covers_core_docs(self) -> None:
        readme = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
        required = [
            "docs/技术实施方案.md",
            "docs/工程规范.md",
            "docs/adr/ADR-0001-项目独立化与协作架构.md",
            "reports/M0-1_耳标检测复测.md",
            "reports/M0-2_标注材料准备.md",
            "data/annotations/cow_body_val/README_标注规范.md",
        ]
        missing = [r for r in required if r not in readme]
        self.assertEqual(missing, [], f"README 文档地图缺少: {missing}")

    def test_adr_naming(self) -> None:
        adr_dir = PROJECT_ROOT / "docs" / "adr"
        self.assertTrue(adr_dir.is_dir(), "docs/adr 不存在")
        bad = [p.name for p in adr_dir.glob("*.md")
               if not re.match(r"^ADR-\d{4}-.+\.md$", p.name)]
        self.assertEqual(bad, [], f"ADR 命名不规范: {bad}")

    def test_technical_plan_exists(self) -> None:
        plan = PROJECT_ROOT / "docs" / "技术实施方案.md"
        self.assertTrue(plan.is_file())
        self.assertIn("技术实施方案", plan.read_text(encoding="utf-8")[:200])


if __name__ == "__main__":
    unittest.main(verbosity=2)
