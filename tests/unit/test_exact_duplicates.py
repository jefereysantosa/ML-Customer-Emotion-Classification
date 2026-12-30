import unittest

import pandas as pd

from customer_emotion.data.clean import (
    build_exact_duplicate_audit,
    find_exact_duplicate_groups,
)


class ExactDuplicateAuditTest(unittest.TestCase):
    def test_detects_duplicate_groups_including_null_values(self) -> None:
        frame = pd.DataFrame(
            {
                "Customer Review": ["Bagus", "Bagus", "Bagus", None, None, "Lain"],
                "Emotion": ["Happy", "Happy", "Happy", "Love", "Love", "Happy"],
                "Rating": [5, 5, 5, float("nan"), float("nan"), 1],
            }
        )

        groups = find_exact_duplicate_groups(frame)
        report = build_exact_duplicate_audit(frame)

        self.assertEqual(len(groups), 5)
        self.assertEqual(report["row_count"], 6)
        self.assertEqual(report["duplicate_group_count"], 2)
        self.assertEqual(report["duplicate_row_count"], 5)
        self.assertEqual(report["redundant_row_count"], 3)
        self.assertEqual(report["redundant_row_percentage"], 50.0)
        self.assertEqual(report["unique_row_count"], 3)
        self.assertEqual(report["largest_group_size"], 3)
        self.assertEqual(report["groups"][0]["row_positions"], [0, 1, 2])
        self.assertEqual(report["groups"][1]["row_positions"], [3, 4])

    def test_nonconsecutive_duplicates_are_stable_and_input_is_unchanged(self) -> None:
        frame = pd.DataFrame({"text": ["A", "B", "A"], "value": [1, 2, 1]})
        original = frame.copy(deep=True)

        groups = find_exact_duplicate_groups(frame)
        build_exact_duplicate_audit(frame)

        self.assertEqual(groups["duplicate_group_id"].tolist(), ["DG0001", "DG0001"])
        self.assertEqual(groups["row_position"].tolist(), [0, 2])
        self.assertEqual(groups["group_size"].tolist(), [2, 2])
        pd.testing.assert_frame_equal(frame, original)

    def test_unique_rows_produce_empty_groups(self) -> None:
        frame = pd.DataFrame({"text": ["A", "B"], "value": [1, 2]})

        report = build_exact_duplicate_audit(frame)

        self.assertEqual(report["duplicate_group_count"], 0)
        self.assertEqual(report["duplicate_row_count"], 0)
        self.assertEqual(report["redundant_row_count"], 0)
        self.assertEqual(report["unique_row_count"], 2)
        self.assertEqual(report["groups"], [])

    def test_empty_frame_has_zero_counts(self) -> None:
        frame = pd.DataFrame({"text": pd.Series([], dtype="object")})

        report = build_exact_duplicate_audit(frame)

        self.assertEqual(report["row_count"], 0)
        self.assertEqual(report["duplicate_group_count"], 0)
        self.assertEqual(report["duplicate_row_percentage"], 0.0)
        self.assertEqual(report["redundant_row_percentage"], 0.0)
        self.assertEqual(report["unique_row_count"], 0)


if __name__ == "__main__":
    unittest.main()
