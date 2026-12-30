import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from customer_emotion.data.clean import (
    add_normalized_review,
    write_ambiguous_reviews,
)


class AmbiguousReviewExportTest(unittest.TestCase):
    def test_exports_ambiguous_rows_and_summary(self) -> None:
        frame = pd.DataFrame(
            {
                "Customer Review": [
                    "Sama",
                    "SAMA",
                    "sama",
                    "Konsisten",
                    "KONSISTEN",
                    "Unik",
                    None,
                ],
                "Emotion": [
                    "Happy",
                    "Love",
                    "Happy",
                    "Sadness",
                    "Sadness",
                    "Happy",
                    "Love",
                ],
            },
            index=[10, 11, 12, 13, 14, 15, 16],
        )
        normalized = add_normalized_review(frame)
        with TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory) / "nested" / "ambiguous"

            result = write_ambiguous_reviews(normalized, output_dir)

            reviews_path = output_dir / "ambiguous_reviews.csv"
            summary_path = output_dir / "ambiguous_summary.json"
            self.assertTrue(reviews_path.is_file())
            self.assertTrue(summary_path.is_file())
            self.assertEqual(len(result.reviews), 3)
            self.assertEqual(
                list(result.reviews.columns[:4]),
                [
                    "conflict_group_id",
                    "source_row_position",
                    "conflict_group_size",
                    "conflict_label_count",
                ],
            )
            self.assertEqual(result.reviews.index.tolist(), [10, 11, 12])
            self.assertEqual(result.reviews["source_row_position"].tolist(), [0, 1, 2])
            self.assertEqual(result.reviews["conflict_group_id"].unique().tolist(), ["CG0001"])
            self.assertEqual(result.reviews["conflict_group_size"].tolist(), [3, 3, 3])
            self.assertEqual(result.reviews["conflict_label_count"].tolist(), [2, 2, 2])
            self.assertEqual(result.reviews["Customer Review"].tolist(), ["Sama", "SAMA", "sama"])
            exported = pd.read_csv(reviews_path)
            self.assertEqual(len(exported), 3)
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            self.assertEqual(summary["conflict_group_count"], 1)
            self.assertEqual(summary["conflicting_row_count"], 3)
            self.assertEqual(summary["groups"][0]["label_counts"], {"Happy": 2, "Love": 1})
            self.assertEqual(summary["groups"][0]["row_positions"], [0, 1, 2])

    def test_no_conflicts_writes_empty_csv_with_headers_and_empty_summary(self) -> None:
        frame = pd.DataFrame(
            {"Customer Review": ["Bagus", "BAGUS"], "Emotion": ["Happy", "Happy"]}
        )
        normalized = add_normalized_review(frame)
        with TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory)

            result = write_ambiguous_reviews(normalized, output_dir)

            self.assertTrue(result.reviews.empty)
            exported = pd.read_csv(output_dir / "ambiguous_reviews.csv")
            self.assertTrue(exported.empty)
            self.assertIn("conflict_group_id", exported.columns)
            self.assertIn("Customer Review", exported.columns)
            summary = json.loads((output_dir / "ambiguous_summary.json").read_text())
            self.assertEqual(summary["conflict_group_count"], 0)
            self.assertEqual(summary["groups"], [])

    def test_existing_export_metadata_is_not_overwritten(self) -> None:
        frame = pd.DataFrame(
            {
                "normalized_review": ["sama", "sama"],
                "Emotion": ["Happy", "Love"],
                "conflict_group_id": ["lama", "lama"],
            }
        )
        with TemporaryDirectory() as temporary_directory:
            with self.assertRaisesRegex(ValueError, "sudah ada"):
                write_ambiguous_reviews(frame, temporary_directory)


if __name__ == "__main__":
    unittest.main()
