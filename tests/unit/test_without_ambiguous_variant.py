import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from customer_emotion.data.variants import (
    build_deduplicated_data,
    remove_ambiguous_reviews,
    write_without_ambiguous,
)


class WithoutAmbiguousVariantTest(unittest.TestCase):
    def test_removes_all_conflict_members_and_writes_variant(self) -> None:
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
        deduplicated = build_deduplicated_data(frame).deduplicated
        original = deduplicated.copy(deep=True)
        with TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory)

            result = write_without_ambiguous(deduplicated, output_dir)

            self.assertEqual(result.without_ambiguous.index.tolist(), [0, 5])
            self.assertEqual(
                result.without_ambiguous["normalized_review"].tolist(),
                ["bagus", "unik"],
            )
            self.assertEqual(result.report["input_row_count"], 4)
            self.assertEqual(result.report["ambiguous_group_count"], 1)
            self.assertEqual(result.report["removed_row_count"], 2)
            self.assertEqual(result.report["output_row_count"], 2)
            self.assertEqual(result.report["output_conflict_group_count"], 0)
            self.assertTrue(result.report["reconciliation_passed"])
            self.assertEqual(result.ambiguous["source_row_position"].tolist(), [1, 2])
            exported = pd.read_csv(output_dir / "without_ambiguous.csv")
            self.assertEqual(exported["normalized_review"].tolist(), ["bagus", "unik"])
            pd.testing.assert_frame_equal(deduplicated, original)

    def test_no_conflicts_returns_identity_copy(self) -> None:
        frame = pd.DataFrame(
            {
                "normalized_review": ["bagus", "unik"],
                "Emotion": ["Happy", "Love"],
            }
        )

        result = remove_ambiguous_reviews(frame)

        self.assertIsNot(result.without_ambiguous, frame)
        pd.testing.assert_frame_equal(result.without_ambiguous, frame)
        self.assertTrue(result.ambiguous.empty)
        self.assertEqual(result.report["removed_row_count"], 0)
        self.assertTrue(result.report["reconciliation_passed"])

    def test_empty_frame_writes_stable_empty_variant(self) -> None:
        frame = pd.DataFrame(
            {
                "normalized_review": pd.Series([], dtype="string"),
                "Emotion": pd.Series([], dtype="object"),
            }
        )
        with TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory)

            result = write_without_ambiguous(frame, output_dir)

            self.assertTrue(result.without_ambiguous.empty)
            self.assertEqual(result.report["output_row_count"], 0)
            self.assertTrue(result.report["reconciliation_passed"])
            exported = pd.read_csv(output_dir / "without_ambiguous.csv")
            self.assertTrue(exported.empty)
            self.assertIn("normalized_review", exported.columns)


if __name__ == "__main__":
    unittest.main()
