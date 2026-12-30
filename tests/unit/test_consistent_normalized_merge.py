import unittest

import pandas as pd

from customer_emotion.data.clean import (
    add_normalized_review,
    merge_consistent_normalized_reviews,
)


class ConsistentNormalizedMergeTest(unittest.TestCase):
    def test_merges_only_consistent_groups_and_records_provenance(self) -> None:
        frame = pd.DataFrame(
            {
                "Customer Review": [
                    " Bagus ",
                    "BAGUS",
                    "Sama",
                    "SAMA",
                    "Lain",
                    "LAIN",
                    "Unik",
                    None,
                    "Null label",
                    "NULL LABEL",
                ],
                "Emotion": [
                    "Happy",
                    "Happy",
                    "Happy",
                    "Love",
                    "Love",
                    "Love",
                    "Happy",
                    "Happy",
                    None,
                    None,
                ],
            },
            index=list(range(100, 110)),
        )
        normalized = add_normalized_review(frame)
        original = normalized.copy(deep=True)

        result = merge_consistent_normalized_reviews(normalized)

        self.assertEqual(
            result.merged.index.tolist(),
            [100, 102, 103, 104, 106, 107, 108, 109],
        )
        self.assertEqual(result.report["input_row_count"], 10)
        self.assertEqual(result.report["output_row_count"], 8)
        self.assertEqual(result.report["removed_row_count"], 2)
        self.assertEqual(result.report["merged_group_count"], 2)
        self.assertEqual(result.report["source_rows_mapped"], 10)
        self.assertTrue(result.report["reconciliation_passed"])
        provenance = result.provenance
        self.assertEqual(
            provenance["retained_row_position"].tolist(),
            [0, 2, 3, 4, 6, 7, 8, 9],
        )
        self.assertEqual(provenance.loc[0, "source_row_positions"], [0, 1])
        self.assertEqual(provenance.loc[0, "removed_row_positions"], [1])
        self.assertEqual(provenance.loc[0, "normalized_group_id"], "NG0001")
        self.assertEqual(provenance.loc[0, "normalized_review"], "bagus")
        self.assertEqual(provenance.loc[1, "source_row_positions"], [2])
        self.assertEqual(provenance.loc[2, "source_row_positions"], [3])
        self.assertIsNone(provenance.loc[1, "normalized_group_id"])
        self.assertIsNone(provenance.loc[2, "normalized_group_id"])
        self.assertEqual(provenance.loc[3, "source_row_positions"], [4, 5])
        self.assertEqual(provenance.loc[3, "normalized_group_id"], "NG0002")
        pd.testing.assert_frame_equal(normalized, original)

    def test_conflicting_labels_are_not_merged(self) -> None:
        frame = pd.DataFrame(
            {"Customer Review": ["Sama", "SAMA"], "Emotion": ["Happy", "Love"]}
        )
        normalized = add_normalized_review(frame)

        result = merge_consistent_normalized_reviews(normalized)

        pd.testing.assert_frame_equal(result.merged, normalized)
        self.assertEqual(result.report["removed_row_count"], 0)
        self.assertEqual(result.report["merged_group_count"], 0)
        self.assertEqual(result.provenance["source_row_positions"].tolist(), [[0], [1]])
        self.assertTrue(result.report["reconciliation_passed"])

    def test_empty_frame_returns_stable_empty_outputs(self) -> None:
        frame = pd.DataFrame(
            {
                "normalized_review": pd.Series([], dtype="string"),
                "Emotion": pd.Series([], dtype="object"),
            }
        )

        result = merge_consistent_normalized_reviews(frame)

        self.assertTrue(result.merged.empty)
        self.assertTrue(result.provenance.empty)
        self.assertEqual(
            list(result.provenance.columns),
            [
                "retained_row_position",
                "source_row_positions",
                "removed_row_positions",
                "source_row_count",
                "normalized_group_id",
                "normalized_review",
            ],
        )
        self.assertEqual(result.report["source_rows_mapped"], 0)
        self.assertTrue(result.report["reconciliation_passed"])


if __name__ == "__main__":
    unittest.main()
