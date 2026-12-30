import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from customer_emotion.data.variants import (
    build_deduplicated_data,
    write_raw_and_deduplicated,
)


class DeduplicatedVariantTest(unittest.TestCase):
    def test_applies_exact_then_normalized_deduplication(self) -> None:
        frame = pd.DataFrame(
            {
                "Customer Review": [
                    " Bagus ",
                    "BAGUS",
                    "Sama",
                    "SAMA",
                    " Bagus ",
                    "Unik",
                ],
                "Emotion": ["Happy", "Happy", "Happy", "Love", "Happy", "Sadness"],
                "Meta": ["x", "y", "z", "z", "x", "u"],
            }
        )
        original = frame.copy(deep=True)

        result = build_deduplicated_data(frame)

        self.assertEqual(result.deduplicated.index.tolist(), [0, 2, 3, 5])
        self.assertEqual(
            result.deduplicated["normalized_review"].tolist(),
            ["bagus", "sama", "sama", "unik"],
        )
        self.assertEqual(result.report["input_row_count"], 6)
        self.assertEqual(result.report["after_exact_deduplication_row_count"], 5)
        self.assertEqual(result.report["output_row_count"], 4)
        self.assertEqual(result.report["total_removed_row_count"], 2)
        self.assertEqual(result.report["exact_duplicates"]["removed_row_count"], 1)
        self.assertEqual(result.report["normalized_merge"]["removed_row_count"], 1)
        self.assertEqual(result.report["conflicts"]["conflict_group_count"], 1)
        self.assertEqual(len(result.exact_provenance), 5)
        self.assertEqual(len(result.normalized_provenance), 4)
        self.assertTrue(result.report["reconciliation_passed"])
        pd.testing.assert_frame_equal(frame, original)

    def test_writes_raw_and_deduplicated_csv_files(self) -> None:
        frame = pd.DataFrame(
            {"Customer Review": ["A", "B"], "Emotion": ["Happy", "Love"]}
        )
        with TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory) / "nested" / "processed"

            result = write_raw_and_deduplicated(frame, output_dir)

            raw = pd.read_csv(output_dir / "raw.csv")
            deduplicated = pd.read_csv(output_dir / "deduplicated.csv")
            self.assertEqual(len(raw), 2)
            self.assertEqual(len(deduplicated), 2)
            self.assertEqual(raw["Customer Review"].tolist(), ["A", "B"])
            self.assertEqual(
                deduplicated["normalized_review"].tolist(),
                ["a", "b"],
            )
            self.assertTrue(result.report["reconciliation_passed"])

    def test_empty_frame_writes_stable_empty_variants(self) -> None:
        frame = pd.DataFrame(
            {
                "Customer Review": pd.Series([], dtype="object"),
                "Emotion": pd.Series([], dtype="object"),
            }
        )
        with TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory)

            result = write_raw_and_deduplicated(frame, output_dir)

            self.assertTrue(result.deduplicated.empty)
            self.assertEqual(result.report["output_row_count"], 0)
            self.assertTrue(result.report["reconciliation_passed"])
            self.assertIn("Customer Review", pd.read_csv(output_dir / "raw.csv").columns)
            deduplicated = pd.read_csv(output_dir / "deduplicated.csv")
            self.assertTrue(deduplicated.empty)
            self.assertIn("normalized_review", deduplicated.columns)


if __name__ == "__main__":
    unittest.main()
