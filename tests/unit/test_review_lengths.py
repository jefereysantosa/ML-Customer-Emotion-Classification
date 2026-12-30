import unittest

import pandas as pd

from customer_emotion.data.text_audit import (
    build_review_length_audit,
    extract_review_lengths,
)


class ReviewLengthAuditTest(unittest.TestCase):
    def test_reports_character_word_and_token_distributions(self) -> None:
        frame = pd.DataFrame(
            {
                "Customer Review": [
                    "Bagus",
                    "Sangat bagus!",
                    "tidak,bagus sekali",
                    None,
                    "   ",
                    123,
                ]
            }
        )

        report = build_review_length_audit(frame)

        self.assertEqual(report["row_count"], 6)
        self.assertEqual(report["valid_review_count"], 3)
        self.assertEqual(report["null_review_count"], 1)
        self.assertEqual(report["blank_string_count"], 1)
        self.assertEqual(report["non_string_count"], 1)
        characters = report["metrics"]["character_count"]
        self.assertEqual(characters["count"], 3)
        self.assertEqual(characters["min"], 5)
        self.assertEqual(characters["p25"], 9.0)
        self.assertEqual(characters["median"], 13.0)
        self.assertEqual(characters["p75"], 15.5)
        self.assertEqual(characters["max"], 18)
        self.assertEqual(characters["mean"], 12.0)
        words = report["metrics"]["word_count"]
        self.assertEqual(words["min"], 1)
        self.assertEqual(words["max"], 2)
        self.assertAlmostEqual(words["mean"], 5 / 3)
        tokens = report["metrics"]["token_count"]
        self.assertEqual(tokens["min"], 1)
        self.assertEqual(tokens["median"], 2.0)
        self.assertEqual(tokens["max"], 3)
        self.assertEqual(tokens["mean"], 2.0)

    def test_all_invalid_reviews_have_null_statistics(self) -> None:
        frame = pd.DataFrame({"Customer Review": [None, " ", 123]})

        report = build_review_length_audit(frame)

        self.assertEqual(report["valid_review_count"], 0)
        self.assertEqual(report["null_review_count"], 1)
        self.assertEqual(report["blank_string_count"], 1)
        self.assertEqual(report["non_string_count"], 1)
        for metric_report in report["metrics"].values():
            self.assertEqual(metric_report["count"], 0)
            for statistic in ("min", "p25", "median", "p75", "max", "mean"):
                self.assertIsNone(metric_report[statistic])

    def test_missing_text_column_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "Customer Review"):
            build_review_length_audit(pd.DataFrame({"Review": ["Bagus"]}))


class ReviewLengthExtractionTest(unittest.TestCase):
    def test_extracts_valid_reviews_with_original_row_positions(self) -> None:
        frame = pd.DataFrame(
            {"Customer Review": ["Bagus", None, "Sangat bagus!", 123, " "]}
        )

        lengths = extract_review_lengths(frame)

        self.assertEqual(lengths["row_position"].tolist(), [0, 2])
        self.assertEqual(lengths["character_count"].tolist(), [5, 13])
        self.assertEqual(lengths["word_count"].tolist(), [1, 2])
        self.assertEqual(lengths["token_count"].tolist(), [1, 2])

    def test_extracts_empty_table_with_stable_columns(self) -> None:
        frame = pd.DataFrame({"Customer Review": [None, " ", 123]})

        lengths = extract_review_lengths(frame)

        self.assertTrue(lengths.empty)
        self.assertEqual(
            list(lengths.columns),
            ["row_position", "character_count", "word_count", "token_count"],
        )


if __name__ == "__main__":
    unittest.main()
