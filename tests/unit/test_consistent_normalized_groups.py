import unittest

import pandas as pd

from customer_emotion.data.clean import (
    add_normalized_review,
    build_consistent_normalized_audit,
    find_consistent_normalized_groups,
)


class ConsistentNormalizedGroupTest(unittest.TestCase):
    def test_detects_only_complete_groups_with_one_consistent_label(self) -> None:
        frame = pd.DataFrame(
            {
                "Customer Review": [
                    " Bagus  sekali ",
                    "bagus sekali",
                    "BAGUS SEKALI",
                    "bagus sekali",
                    "Lain",
                    "LAIN",
                    "Unik",
                    None,
                    None,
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
                    "Happy",
                ],
            }
        )
        normalized = add_normalized_review(frame)
        original = normalized.copy(deep=True)

        groups = find_consistent_normalized_groups(normalized)
        report = build_consistent_normalized_audit(normalized)

        self.assertEqual(groups["normalized_group_id"].tolist(), ["NG0001", "NG0001"])
        self.assertEqual(groups["normalized_review"].tolist(), ["lain", "lain"])
        self.assertEqual(groups["label"].tolist(), ["Love", "Love"])
        self.assertEqual(groups["row_position"].tolist(), [4, 5])
        self.assertEqual(report["normalized_row_count"], 7)
        self.assertEqual(report["unique_normalized_review_count"], 3)
        self.assertEqual(report["null_normalized_count"], 2)
        self.assertEqual(report["consistent_group_count"], 1)
        self.assertEqual(report["consistent_duplicate_row_count"], 2)
        self.assertEqual(report["redundant_row_count"], 1)
        self.assertEqual(report["groups"][0]["row_positions"], [4, 5])
        pd.testing.assert_frame_equal(normalized, original)

    def test_group_with_null_label_is_not_consistent(self) -> None:
        frame = pd.DataFrame(
            {
                "Customer Review": ["Sama", "SAMA", "Sama"],
                "Emotion": ["Happy", None, "Happy"],
            }
        )
        normalized = add_normalized_review(frame)

        report = build_consistent_normalized_audit(normalized)

        self.assertEqual(report["consistent_group_count"], 0)
        self.assertEqual(report["groups"], [])

    def test_blank_normalized_keys_remain_auditable(self) -> None:
        frame = pd.DataFrame(
            {"Customer Review": [" ", "", "\n"], "Emotion": ["Happy"] * 3}
        )
        normalized = add_normalized_review(frame)

        groups = find_consistent_normalized_groups(normalized)
        report = build_consistent_normalized_audit(normalized)

        self.assertEqual(groups["row_position"].tolist(), [0, 1, 2])
        self.assertEqual(groups["normalized_review"].tolist(), ["", "", ""])
        self.assertEqual(report["blank_normalized_count"], 3)
        self.assertEqual(report["consistent_group_count"], 1)
        self.assertEqual(report["redundant_row_count"], 2)

    def test_missing_required_columns_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "normalized_review"):
            find_consistent_normalized_groups(pd.DataFrame({"Emotion": ["Happy"]}))
        with self.assertRaisesRegex(ValueError, "Emotion"):
            find_consistent_normalized_groups(
                pd.DataFrame({"normalized_review": ["bagus"]})
            )


if __name__ == "__main__":
    unittest.main()
