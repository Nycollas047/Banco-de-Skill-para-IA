import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from catalog import catalog


class CatalogTests(unittest.TestCase):
    def test_lists_only_real_skills_and_reports_broken_ones(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name, text in (("good", "---\nname: good\ndescription: >-\n  Does a\n  thing.\n---\nbody\n"),
                               ("broken", "no header\n")):
                (root / name).mkdir()
                (root / name / "SKILL.md").write_text(text, encoding="utf-8")
            report = catalog([root, root / "missing"])
        self.assertEqual([s["name"] for s in report["skills"]], ["good"])
        self.assertEqual(report["skills"][0]["description"], "Does a thing.")
        self.assertEqual(len(report["problems"]), 2)

    def test_finds_nested_skills_and_keeps_quotes(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for place in ("plugin/skills/deep", "other/deep"):
                (root / place).mkdir(parents=True)
                (root / place / "SKILL.md").write_text(
                    '---\nname: deep\ndescription: Use when the user says "go" # note\n---', encoding="utf-8")
            (root / "empty").mkdir()
            report = catalog([root, root / "empty"])
            twice = catalog([root, root / "other"])
        self.assertEqual(report["count"], 2)
        self.assertEqual(report["skills"][0]["description"], 'Use when the user says "go"')
        self.assertTrue(any("more than one" in p for p in report["problems"]))
        self.assertTrue(any(p.startswith("no SKILL.md") for p in report["problems"]))
        self.assertEqual(twice["count"], 2)


if __name__ == "__main__":
    unittest.main()
