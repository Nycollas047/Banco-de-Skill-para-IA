import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import screens  # noqa: E402


class ScreensTest(unittest.TestCase):
    def setUp(self):
        self.data = screens.load()

    def test_data_is_valid(self):
        self.assertEqual(screens.validate(self.data), [])

    def test_generated_table_is_up_to_date(self):
        saved = (ROOT / "references" / "screens.md").read_text(encoding="utf-8")
        self.assertEqual(saved, screens.table(self.data))

    def test_density_and_aspect(self):
        deck = screens.device(self.data, "steam-deck-oled")
        self.assertAlmostEqual(screens.ppi(deck), 203.98, places=1)
        self.assertEqual(screens.aspect(deck["width"], deck["height"]), "16:10")
        self.assertEqual(screens.aspect(5120, 1440), "32:9")

    def test_equivalent_keeps_physical_size(self):
        px = screens.equivalent(self.data, 12, "steam-deck-oled", "ayn-thor-top")
        a = screens.device(self.data, "steam-deck-oled")
        b = screens.device(self.data, "ayn-thor-top")
        self.assertAlmostEqual(screens.px_to_mm(a, 12), screens.px_to_mm(b, px), places=6)
        self.assertAlmostEqual(px, 21.6, places=1)

    def test_text_rules(self):
        deck = screens.device(self.data, "steam-deck-oled")
        status = lambda px: screens.check_text(self.data, deck, px)["checks"][0]["status"]
        self.assertEqual(status(8), "abaixo do mínimo")
        self.assertEqual(status(9), "atende o mínimo")
        self.assertEqual(status(12), "atende o recomendado")

    def test_extrapolated_rule_is_marked(self):
        legion = screens.device(self.data, "legion-go-2")
        self.assertEqual(screens.text_rule(self.data, "xbox-handheld", legion), (16, 20, True))

    def test_mobile_rule_numbers_quoted_in_notes(self):
        for ident, expected in (("ayn-thor-top", 67), ("ayn-thor-bottom", 76)):
            screen = screens.device(self.data, ident)
            self.assertEqual(screens.text_rule(self.data, "xag-mobile", screen)[0], expected)
            self.assertIn(f"{expected} px", screen["note"])

    def test_screen_without_rule_says_so(self):
        thor = screens.device(self.data, "ayn-thor-top")
        self.assertIn("note", screens.check_text(self.data, thor, 14))

    def test_fit_strategies(self):
        result = screens.fit((1920, 1080), (1280, 800))
        self.assertAlmostEqual(result["fit_scale"], 2 / 3)
        self.assertEqual(result["bars_px"], (0.0, 40.0))
        self.assertEqual(result["expand_canvas"], (1920, 1200))
        self.assertEqual(screens.fit((320, 180), (1280, 800))["integer_scale"], 4)

    def test_audit_gives_size_to_draw_in_base(self):
        deck, = screens.audit(self.data, (1920, 1080), [13, 14, 18], ["steam-deck-lcd"])
        self.assertEqual(deck["draw_at_least_in_base"],
                         [dict(rule="valve-deck", min_px=14, recommended_px=18, extrapolated=False)])
        self.assertEqual([t["status"]["valve-deck"] for t in deck["texts"]],
                         ["abaixo do mínimo", "atende o mínimo", "atende o recomendado"])

    def test_audit_default_targets_have_rules(self):
        for entry in screens.audit(self.data, (1920, 1080), [20]):
            self.assertTrue(entry["draw_at_least_in_base"], entry["screen"])
        thor, = screens.audit(self.data, (1920, 1080), [20], ["ayn-thor-top"])
        self.assertIn("note", thor)

    def test_round_area(self):
        area = screens.round_area(192, line_top=0, line_height=10)
        self.assertAlmostEqual(area["square_side"], 192 / math.sqrt(2))
        self.assertEqual(area["line_width"], 0)
        self.assertAlmostEqual(screens.round_area(100, 45, 10)["line_width"], 2 * math.sqrt(45 * 55))

    def test_bad_input_is_refused(self):
        with self.assertRaises(SystemExit):
            screens.device(self.data, "nao-existe")
        with self.assertRaises(SystemExit):
            screens.parse_resolution(self.data, "0x0")
        with self.assertRaises(SystemExit):
            screens.main(["text", "--screen", "switch-2", "--px", "-1"])


if __name__ == "__main__":
    unittest.main()
