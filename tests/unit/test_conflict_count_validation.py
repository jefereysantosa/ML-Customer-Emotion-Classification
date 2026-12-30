import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from customer_emotion.data.clean import (
    add_normalized_review,
    validate_conflict_group_count,
    write_ambiguous_reviews,
)


def conflict_frame() -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "Customer Review": ["Sama", "SAMA", "Unik"],
            "Emotion": ["Happy", "Love", "Happy"],
        }
    )
    return add_normalized_review(frame)


class ConflictCountValidationTest(unittest.TestCase):
    def test_matching_expected_count_is_recorded_in_export(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory) / "audit"

            result = write_ambiguous_reviews(
                conflict_frame(),
                output_dir,
                expected_conflict_groups=1,
            )

            self.assertEqual(result.report["conflict_group_count"], 1)
            self.assertEqual(result.report["expected_conflict_group_count"], 1)
            self.assertTrue(result.report["matches_expected_conflict_group_count"])
            summary = json.loads(
                (output_dir / "ambiguous_summary.json").read_text(encoding="utf-8")
            )
            self.assertTrue(summary["matches_expected_conflict_group_count"])

    def test_mismatched_count_is_rejected_before_artifacts_are_written(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory) / "audit"

            with self.assertRaisesRegex(ValueError, "kelompok konflik 1, seharusnya 2"):
                write_ambiguous_reviews(
                    conflict_frame(),
                    output_dir,
                    expected_conflict_groups=2,
                )

            self.assertFalse(output_dir.exists())

    def test_negative_expected_count_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "tidak boleh negatif"):
            validate_conflict_group_count({"conflict_group_count": 0}, -1)


if __name__ == "__main__":
    unittest.main()
