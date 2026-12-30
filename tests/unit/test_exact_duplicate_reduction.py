import unittest

import pandas as pd

from customer_emotion.data.clean import reduce_exact_duplicates


class ExactDuplicateReductionTest(unittest.TestCase):
    def test_keeps_first_rows_and_records_complete_provenance(self) -> None:
        frame = pd.DataFrame(
            {
                "Customer Review": ["Bagus", "Bagus", "Bagus", None, None, "Lain"],
                "Emotion": ["Happy", "Happy", "Happy", "Love", "Love", "Happy"],
                "Rating": [5, 5, 5, float("nan"), float("nan"), 1],
            },
            index=[10, 11, 12, 13, 14, 15],
        )
        original = frame.copy(deep=True)

        result = reduce_exact_duplicates(frame)

        self.assertEqual(result.deduplicated.index.tolist(), [10, 13, 15])
        self.assertEqual(
            result.deduplicated["Customer Review"].tolist(),
            ["Bagus", None, "Lain"],
        )
        self.assertEqual(result.report["input_row_count"], 6)
        self.assertEqual(result.report["output_row_count"], 3)
        self.assertEqual(result.report["removed_row_count"], 3)
        self.assertEqual(result.report["duplicate_group_count"], 2)
        self.assertEqual(result.report["source_rows_mapped"], 6)
        self.assertTrue(result.report["reconciliation_passed"])
        provenance = result.provenance
        self.assertEqual(provenance["retained_row_position"].tolist(), [0, 3, 5])
        self.assertEqual(provenance.loc[0, "source_row_positions"], [0, 1, 2])
        self.assertEqual(provenance.loc[0, "removed_row_positions"], [1, 2])
        self.assertEqual(provenance.loc[0, "duplicate_group_id"], "DG0001")
        self.assertEqual(provenance.loc[1, "source_row_positions"], [3, 4])
        self.assertEqual(provenance.loc[1, "removed_row_positions"], [4])
        self.assertIsNone(provenance.loc[2, "duplicate_group_id"])
        self.assertEqual(provenance.loc[2, "source_row_positions"], [5])
        pd.testing.assert_frame_equal(frame, original)

    def test_unique_rows_are_copied_with_identity_provenance(self) -> None:
        frame = pd.DataFrame({"text": ["A", "B"], "value": [1, 2]})

        result = reduce_exact_duplicates(frame)

        self.assertIsNot(result.deduplicated, frame)
        pd.testing.assert_frame_equal(result.deduplicated, frame)
        self.assertEqual(result.report["removed_row_count"], 0)
        self.assertEqual(result.provenance["source_row_positions"].tolist(), [[0], [1]])
        self.assertEqual(result.provenance["removed_row_positions"].tolist(), [[], []])
        self.assertEqual(result.provenance["duplicate_group_id"].tolist(), [None, None])
        self.assertTrue(result.report["reconciliation_passed"])

    def test_empty_frame_returns_empty_outputs_and_passes_reconciliation(self) -> None:
        frame = pd.DataFrame({"text": pd.Series([], dtype="object")})

        result = reduce_exact_duplicates(frame)

        self.assertTrue(result.deduplicated.empty)
        self.assertTrue(result.provenance.empty)
        self.assertEqual(
            list(result.provenance.columns),
            [
                "retained_row_position",
                "source_row_positions",
                "removed_row_positions",
                "source_row_count",
                "duplicate_group_id",
            ],
        )
        self.assertEqual(result.report["input_row_count"], 0)
        self.assertEqual(result.report["output_row_count"], 0)
        self.assertEqual(result.report["source_rows_mapped"], 0)
        self.assertTrue(result.report["reconciliation_passed"])


if __name__ == "__main__":
    unittest.main()
