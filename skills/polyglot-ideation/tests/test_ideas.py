import copy
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import ideas  # noqa: E402


class IdeasTest(unittest.TestCase):
    def setUp(self):
        self.data = json.loads((ROOT / "evaluations" / "example-shader.json").read_text(encoding="utf-8"))

    def test_example_is_valid(self):
        self.assertEqual(ideas.validate(self.data), [])

    def test_duplicates_merge_and_keep_their_rounds(self):
        result = ideas.report(self.data, top=20)
        self.assertEqual(result["unique_ideas"], 12)
        by_id = {item["id"]: item for item in result["selected"]}
        self.assertEqual(by_id["a"]["rounds"], ["en", "pt"])
        self.assertEqual(result["rounds"]["en"], dict(role="other", proposed=2, exclusive=1, exclusive_selected=1))

    def test_ties_at_the_cut_are_all_kept(self):
        selected = ideas.report(self.data, top=1)["selected"]
        self.assertEqual({item["id"] for item in selected}, {"a", "h"})

    def test_mistakes_are_reported(self):
        for change in (
            lambda d: d["ideas"][0]["scores"].pop("custo"),
            lambda d: d["ideas"][0]["scores"].update(custo=9),
            lambda d: d["ideas"][6].update(duplicate_of="j"),
            lambda d: d["ideas"][1].update(id="a"),
            lambda d: d["rounds"][1].update(role="base"),
            lambda d: d["ideas"][0].update(round="fr"),
        ):
            broken = copy.deepcopy(self.data)
            change(broken)
            self.assertNotEqual(ideas.validate(broken), [])


if __name__ == "__main__":
    unittest.main()
