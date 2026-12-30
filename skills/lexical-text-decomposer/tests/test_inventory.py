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

    def test_code_needs_consent(self):
        self.assertEqual(main(["python", "-"]), 2)


if __name__ == "__main__":
    unittest.main()
