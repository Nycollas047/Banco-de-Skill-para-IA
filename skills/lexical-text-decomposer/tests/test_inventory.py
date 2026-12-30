import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from inventory import main, python_inventory, text_inventory


class InventoryTests(unittest.TestCase):
    def test_counts_match_the_recorded_evaluations(self):
        report = text_inventory("A inteligência artificial transforma a maneira como aprendemos.")
        self.assertEqual((report["word_count"], report["distinct_forms"], report["punctuation_group_count"]), (8, 7, 1))
        report = text_inventory("Ela viu a ave, e ela viu o ninho.")
        self.assertEqual((report["word_count"], report["distinct_forms"], report["punctuation_group_count"]), (9, 7, 2))

    def test_warns_when_words_have_no_spaces(self):
        self.assertIsNotNone(text_inventory("猫が魚を食べる。")["warning"])

    def test_python_categories_add_up(self):
        report = python_inventory('def somar(a, b): return a + b  # soma\nx = f"{a}!"\n')
        self.assertEqual(sum(report["count_by_type"].values()), report["token_count"])
        self.assertIn('f"{a}!"', [t["token"] for t in report["tokens"]])

    def test_addresses_dates_amounts_and_emoji(self):
        report = text_inventory("Em 30/12/2026 paguei R$ 1.234,56 (25%) a ana.b@exemplo.com.br, veja https://exemplo.com/a?b=1. 😀👍.")
        self.assertEqual(report["words"], ["Em", "30/12/2026", "paguei", "R$", "1.234,56", "25%", "a",
                                           "ana.b@exemplo.com.br", "veja", "https://exemplo.com/a?b=1"])
        self.assertEqual(report["symbols"], ["😀", "👍"])
        self.assertEqual(report["punctuation_groups"][-2:], [".", "."])

    def test_joined_emoji_is_one_symbol(self):
        self.assertEqual(text_inventory("👨\u200d👩\u200d👧 ❤\ufe0f 👍🏽")["symbol_count"], 3)

    def test_special_python_tokens(self):
        report = python_inventory("@dec\ndef f(a):\n    return a @ a, ..., $\n")
        kinds = [(t["token"], t["type"]) for t in report["tokens"]]
        self.assertEqual([k for t, k in kinds if t == "@"], ["language_specific", "operator"])
        self.assertIn(("...", "language_specific"), kinds)
        self.assertIn(("$", "uncertain"), kinds)

    def test_code_needs_consent(self):
        self.assertEqual(main(["python", "-"]), 2)


if __name__ == "__main__":
    unittest.main()
