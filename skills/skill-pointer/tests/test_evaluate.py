import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from catalog import catalog
from evaluate import SCENARIOS, blind, score

DATA = json.loads(SCENARIOS.read_text(encoding="utf-8"))


class EvaluateTests(unittest.TestCase):
    def test_blind_version_hides_the_answers(self):
        self.assertEqual({key for case in blind(DATA) for key in case}, {"id", "request"})

    def test_scenarios_use_unique_ids_and_declared_skills(self):
        ids = [case["id"] for case in DATA["cases"]]
        self.assertEqual(len(ids), len(set(ids)))
        for case in DATA["cases"]:
            self.assertLessEqual(set(case["expected"] + case["optional"]), set(DATA["skills"]), case["id"])

    def test_declared_skills_exist_in_the_repository(self):
        folder = Path(__file__).resolve().parents[2]
        if not (folder / "eco-code-ai").is_dir():
            self.skipTest("installed alone, without the sibling skills")
        self.assertEqual({skill["name"] for skill in catalog([folder])["skills"]}, set(DATA["skills"]))

    def test_scoring_counts_missing_extra_and_invented_skills(self):
        perfect = {case["id"]: case["expected"] for case in DATA["cases"]}
        self.assertEqual(score(DATA, perfect)["correct"], len(DATA["cases"]))
        wrong = dict(perfect, c01=[], c11=["super-fixer"])
        del wrong["c02"]
        result = score(DATA, wrong)
        self.assertEqual(result["correct"], len(DATA["cases"]) - 3)
        by_id = {item["id"]: item for item in result["wrong"]}
        self.assertEqual(by_id["c11"]["invented"], ["super-fixer"])
        self.assertEqual(by_id["c02"]["problem"], "no answer")


if __name__ == "__main__":
    unittest.main()
