"""Tests for deterministic complaint narrative cleaning."""

import unittest

from src.preprocessing.clean_text import clean_narrative


class CleanNarrativeTests(unittest.TestCase):
    def test_normalizes_unicode_entities_redactions_and_whitespace(self):
        text = "  ＡＣＣＯＵＮＴ&nbsp;XX\tWAS  NOT  paid!  "
        self.assertEqual(clean_narrative(text), "account was not paid!")

    def test_preserves_numbers_punctuation_and_negation(self):
        self.assertEqual(
            clean_narrative("I didn't receive $1,200.00 on 03/04."),
            "i didn't receive $1,200.00 on 03/04.",
        )

    def test_removes_standalone_redactions_without_changing_word_suffixes(self):
        self.assertEqual(
            clean_narrative("XX account; suffixXX"),
            "account; suffixxx",
        )

    def test_non_string_and_empty_values_return_empty_text(self):
        self.assertEqual(clean_narrative(None), "")
        self.assertEqual(clean_narrative(" \t\n "), "")


if __name__ == "__main__":
    unittest.main()
