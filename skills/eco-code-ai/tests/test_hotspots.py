import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from hotspots import analyze


class HotspotTests(unittest.TestCase):
    def test_flags_work_repeated_inside_a_loop(self):
        source = "import re\nseen = []\nout = ''\nfor x in items:\n    re.compile('a')\n    if x in seen:\n        out += x\n"
        self.assertEqual([f["line"] for f in analyze(source)], [5, 6, 7])

    def test_names_are_judged_per_function(self):
        source = "def a():\n    seen = []\ndef b(seen):\n    for x in items:\n        x in seen\n"
        self.assertEqual(analyze(source), [])

    def test_ignores_work_done_once(self):
        source = "seen = set()\nfor x in sorted(items):\n    if x in seen:\n        pass\n"
        self.assertEqual(analyze(source), [])

    def test_skips_work_whose_input_changes_and_error_messages(self):
        source = ("for f in files:\n    path = root / f\n    data = json.loads(path.read_text())\n"
                  "    for row in sorted(data):\n        pass\n    if f:\n        raise ValueError(sorted(allowed))\n"
                  "    label = ''\n    label += f\n")
        self.assertEqual(analyze(source), [])

    def test_sees_comprehensions_aliases_annotations_and_plain_concatenation(self):
        source = ("import numpy as np\nfrom copy import deepcopy\nkeep: list = load()\nout = ''\n"
                  "a = [x for x in items if x in keep]\nfor x in items:\n    np.append(arr, x)\n"
                  "    deepcopy(template)\n    out = out + x\n")
        self.assertEqual([f["line"] for f in analyze(source)], [5, 7, 8, 9])


if __name__ == "__main__":
    unittest.main()
