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


if __name__ == "__main__":
    unittest.main()
