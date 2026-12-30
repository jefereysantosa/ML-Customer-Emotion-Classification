import unittest

import pandas as pd

from customer_emotion.data.text_audit import build_slang_short_review_audit


class SlangShortReviewAuditTest(unittest.TestCase):
    def test_detects_candidate_slang_and_configured_terms(self) -> None:
        frame = pd.DataFrame(
            {
                "Customer Review": [
                    "Bagusss bgt b4gus wkwk",
                    "Bgt bagus!!!",
                    "yg bagus",
                    None,
                    " ",
                    123,
                ]
            }
        )

        report = build_slang_short_review_audit(frame, slang_terms=["bagus"])

        slang = report["slang"]
        self.assertTrue(slang["candidate_only"])
        self.assertEqual(slang["configured_terms"], ["bagus"])
        self.assertEqual(slang["unique_candidate_count"], 6)
        self.assertEqual(slang["candidate_occurrence_count"], 8)
        self.assertEqual(slang["reviews_with_candidate_count"], 3)
        self.assertEqual(slang["reviews_with_candidate_percentage"], 100.0)
        candidates = {item["token"]: item for item in slang["candidates"]}
        self.assertEqual(candidates["bgt"]["count"], 2)
        self.assertEqual(candidates["bgt"]["document_frequency"], 2)
        self.assertIn("no_vowel", candidates["bgt"]["reasons"])
        self.assertIn("elongated_repetition", candidates["bagusss"]["reasons"])
        self.assertIn("contains_digits", candidates["b4gus"]["reasons"])
        self.assertIn("laughter", candidates["wkwk"]["reasons"])
        self.assertIn("no_vowel", candidates["yg"]["reasons"])
        self.assertEqual(candidates["bagus"]["count"], 2)
        self.assertEqual(candidates["bagus"]["reasons"], ["configured_slang"])

    def test_detects_short_reviews_and_empty_tokenization(self) -> None:
        frame = pd.DataFrame(
            {
                "Customer Review": [
                    "Bagus",
                    "Sangat bagus",
                    "Ini produk sangat bagus",
                    "!!!",
                    None,
                    " ",
                    123,
                ]
            }
        )

        report = build_slang_short_review_audit(frame)

        short = report["short_reviews"]
        self.assertEqual(short["short_review_count"], 3)
        self.assertEqual(short["short_review_percentage"], 75.0)
        self.assertEqual(short["short_by_word_count"], 3)
        self.assertEqual(short["short_by_character_count"], 2)
        self.assertEqual(short["empty_after_tokenization_count"], 1)
        self.assertEqual(len(short["examples"]), 3)
        self.assertEqual(short["examples"][0]["row_position"], 3)
        self.assertEqual(short["examples"][0]["review"], "!!!")
        self.assertEqual(short["examples"][0]["token_count"], 0)
        self.assertEqual(short["examples"][1]["row_position"], 0)
        self.assertEqual(short["examples"][2]["row_position"], 1)

    def test_invalid_reviews_have_empty_slang_and_short_results(self) -> None:
        frame = pd.DataFrame({"Customer Review": [None, " ", 123]})

        report = build_slang_short_review_audit(frame)

        self.assertEqual(report["valid_review_count"], 0)
        self.assertEqual(report["slang"]["candidates"], [])
        self.assertEqual(report["slang"]["reviews_with_candidate_percentage"], 0.0)
        self.assertEqual(report["short_reviews"]["short_review_count"], 0)
        self.assertEqual(report["short_reviews"]["examples"], [])

    def test_invalid_parameters_are_rejected(self) -> None:
        frame = pd.DataFrame({"Customer Review": ["Bagus"]})

        with self.assertRaisesRegex(ValueError, "top_n"):
            build_slang_short_review_audit(frame, top_n=0)
        with self.assertRaisesRegex(ValueError, "kata"):
            build_slang_short_review_audit(frame, short_word_threshold=-1)
        with self.assertRaisesRegex(ValueError, "karakter"):
            build_slang_short_review_audit(frame, short_character_threshold=-1)

    def test_missing_text_column_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "Customer Review"):
            build_slang_short_review_audit(pd.DataFrame({"Review": ["Bagus"]}))


if __name__ == "__main__":
    unittest.main()
