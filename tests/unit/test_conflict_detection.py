import unittest

import pandas as pd

from customer_emotion.data.clean import (
    add_normalized_review,
    build_conflict_audit,
    find_conflicting_normalized_groups,
)


class ConflictDetectionTest(unittest.TestCase):
    def test_detects_conflicts_with_stable_ids_and_label_counts(self) -> None:
        frame = pd.DataFrame(
            {
                "Customer Review": [
                    " Sama ",
                    "SAMA",
                    "sama",
                    "sama",
                    "Konsisten",
                    "KONSISTEN",
                    "Unik",
                    None,
                    None,
                    "Tiga",
                    "TIGA",
                    "tiga",
                ],
                "Emotion": [
                    "Happy",
                    "Love",
                    "Happy",
                    None,
                    "Sadness",
                    "Sadness",
                    "Happy",
                    "Happy",
                    "Love",
                    "Anger",
                    "Fear",
                    "Sadness",
                ],
            }
        )
        normalized = add_normalized_review(frame)
        original = normalized.copy(deep=True)

        groups = find_conflicting_normalized_groups(normalized)
        report = build_conflict_audit(normalized)

        self.assertEqual(groups["conflict_group_id"].iloc[0], "CG0001")
        self.assertEqual(groups["row_position"].tolist(), [0, 1, 2, 3, 9, 10, 11])
        self.assertEqual(groups["label_count"].tolist(), [2, 2, 2, 2, 3, 3, 3])
        self.assertEqual(report["row_count"], 12)
        self.assertEqual(report["conflict_group_count"], 2)
        self.assertEqual(report["conflicting_row_count"], 7)
        first = report["groups"][0]
        self.assertEqual(first["labels"], ["Happy", "Love"])
        self.assertEqual(first["label_counts"], {"Happy": 2, "Love": 1})
        self.assertEqual(first["null_label_count"], 1)
        self.assertEqual(first["row_positions"], [0, 1, 2, 3])
        second = report["groups"][1]
        self.assertEqual(second["conflict_group_id"], "CG0002")
        self.assertEqual(second["labels"], ["Anger", "Fear", "Sadness"])
        self.assertEqual(second["row_positions"], [9, 10, 11])
        pd.testing.assert_frame_equal(normalized, original)

    def test_one_label_with_null_is_not_a_conflict(self) -> None:
        frame = pd.DataFrame(
            {"Customer Review": ["Sama", "SAMA"], "Emotion": ["Happy", None]}
        )
        normalized = add_normalized_review(frame)

        report = build_conflict_audit(normalized)

        self.assertEqual(report["conflict_group_count"], 0)
        self.assertEqual(report["groups"], [])

    def test_consistent_and_singleton_groups_have_no_conflicts(self) -> None:
        frame = pd.DataFrame(
            {
                "Customer Review": ["Konsisten", "KONSISTEN", "Unik"],
                "Emotion": ["Happy", "Happy", "Love"],
            }
        )
        normalized = add_normalized_review(frame)

        report = build_conflict_audit(normalized)

        self.assertEqual(report["conflict_group_count"], 0)
        self.assertEqual(report["conflicting_row_count"], 0)
        self.assertEqual(report["conflicting_row_percentage"], 0.0)

    def test_missing_required_columns_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "normalized_review"):
            find_conflicting_normalized_groups(pd.DataFrame({"Emotion": ["Happy"]}))
        with self.assertRaisesRegex(ValueError, "Emotion"):
            find_conflicting_normalized_groups(
                pd.DataFrame({"normalized_review": ["bagus"]})
            )


if __name__ == "__main__":
    unittest.main()
