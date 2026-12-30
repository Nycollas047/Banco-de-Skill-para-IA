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

    def test_words_with_combining_marks_stay_whole(self):
        report = text_inventory("\u092e\u0948\u0902 \u0915\u093f\u0924\u093e\u092c \u092a\u095d\u0924\u093e \u0939\u0942\u0901\u0964")
        self.assertEqual((report["word_count"], report["punctuation_group_count"]), (4, 1))
        report = text_inventory("\u0643\u064e\u062a\u064e\u0628\u064e \u0627\u0644\u0648\u064e\u0644\u064e\u062f\u064f.")
        self.assertEqual((report["word_count"], report["punctuation_group_count"]), (2, 1))
        self.assertEqual(text_inventory("\u0645\u06cc\u200c\u0631\u0648\u0645")["word_count"], 1)

    def test_portuguese_times_ordinals_and_acronyms(self):
        report = text_inventory("Às 12h30 o 1º aluno e a 2ª turma saíram dos E.U.A. às 8h.")
        for word in ("12h30", "1º", "2ª", "E.U.A", "8h"):
            self.assertIn(word, report["words"])
        self.assertEqual(report["word_count"], 14)
        self.assertEqual(report["punctuation_groups"], [".", "."])
        self.assertEqual(text_inventory("Fim. A casa.")["words"], ["Fim", "A", "casa"])

    def test_flags_are_one_symbol_each(self):
        report = text_inventory("\U0001F1E7\U0001F1F7\U0001F1EF\U0001F1F5 1\ufe0f\u20e3")
        self.assertEqual(report["symbols"][:2], ["\U0001F1E7\U0001F1F7", "\U0001F1EF\U0001F1F5"])
        self.assertEqual(report["words"], ["1"])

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
