import unittest

import pandas as pd

from customer_emotion.data.text_audit import build_text_style_audit


class TextStyleAuditTest(unittest.TestCase):
    def test_reports_unicode_capitalization_and_punctuation(self) -> None:
        frame = pd.DataFrame(
            {
                "Customer Review": [
                    "BAGUS!!!",
                    "Sangat bagus?",
                    "Produk é😊...",
                    None,
                    " ",
                    123,
                ]
            }
        )

        report = build_text_style_audit(frame)

        self.assertEqual(report["valid_review_count"], 3)
        self.assertEqual(report["null_review_count"], 1)
        self.assertEqual(report["blank_string_count"], 1)
        self.assertEqual(report["non_string_count"], 1)
        characters = report["characters"]
        self.assertEqual(characters["non_ascii_character_count"], 2)
        self.assertEqual(characters["non_ascii_review_count"], 1)
        self.assertEqual(characters["control_character_count"], 0)
        self.assertEqual(characters["symbol_character_count"], 1)
        non_ascii = {item["character"]: item for item in characters["non_ascii"]}
        self.assertEqual(non_ascii["é"]["codepoint"], "U+00E9")
        self.assertEqual(non_ascii["é"]["count"], 1)
        self.assertEqual(non_ascii["😊"]["category"], "So")
        capitalization = report["capitalization"]
        self.assertEqual(capitalization["uppercase_character_count"], 7)
        self.assertEqual(capitalization["lowercase_character_count"], 16)
        self.assertEqual(capitalization["cased_character_count"], 23)
        self.assertAlmostEqual(capitalization["uppercase_ratio"], 700 / 23)
        self.assertEqual(capitalization["all_uppercase_review_count"], 1)
        self.assertEqual(capitalization["uppercase_token_count"], 1)
        punctuation = report["punctuation"]
        self.assertEqual(punctuation["punctuation_character_count"], 7)
        self.assertEqual(punctuation["reviews_with_punctuation_count"], 3)
        self.assertEqual(punctuation["reviews_with_punctuation_percentage"], 100.0)
        self.assertEqual(punctuation["exclamation_mark_count"], 3)
        self.assertEqual(punctuation["question_mark_count"], 1)
        self.assertEqual(punctuation["ellipsis_count"], 1)
        frequencies = {item["character"]: item for item in punctuation["frequencies"]}
        self.assertEqual(frequencies["!"]["count"], 3)
        self.assertEqual(frequencies["!"]["document_frequency"], 1)
        self.assertEqual(frequencies["."]["count"], 3)
        self.assertEqual(frequencies["?"]["count"], 1)

    def test_control_replacement_and_top_n_limit(self) -> None:
        frame = pd.DataFrame({"Customer Review": ["\uFFFD\n😊"]})

        report = build_text_style_audit(frame, top_n=1)

        characters = report["characters"]
        self.assertEqual(characters["control_character_count"], 1)
        self.assertEqual(characters["replacement_character_count"], 1)
        self.assertEqual(characters["symbol_character_count"], 2)
        self.assertEqual(characters["non_ascii_character_count"], 2)
        self.assertEqual(len(characters["non_ascii"]), 1)
        self.assertEqual(characters["non_ascii"][0]["character"], "\uFFFD")

    def test_invalid_reviews_have_zero_style_counts(self) -> None:
        frame = pd.DataFrame({"Customer Review": [None, " ", 123]})

        report = build_text_style_audit(frame)

        self.assertEqual(report["valid_review_count"], 0)
        self.assertEqual(report["capitalization"]["uppercase_ratio"], 0.0)
        self.assertEqual(report["punctuation"]["reviews_with_punctuation_percentage"], 0.0)
        self.assertEqual(report["characters"]["non_ascii"], [])
        self.assertEqual(report["punctuation"]["frequencies"], [])

    def test_invalid_top_n_is_rejected(self) -> None:
        frame = pd.DataFrame({"Customer Review": ["Bagus"]})

        with self.assertRaisesRegex(ValueError, "top_n"):
            build_text_style_audit(frame, top_n=0)

    def test_missing_text_column_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "Customer Review"):
            build_text_style_audit(pd.DataFrame({"Review": ["Bagus"]}))


if __name__ == "__main__":
    unittest.main()
