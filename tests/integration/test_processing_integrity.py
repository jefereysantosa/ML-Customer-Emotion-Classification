import unittest
from copy import deepcopy

import pandas as pd

from customer_emotion.data.variants import (
    DeduplicatedDataResult,
    WithoutAmbiguousResult,
    build_deduplicated_data,
    remove_ambiguous_reviews,
    validate_processing_integrity,
)


def sample_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Customer Review": [" Bagus ", "BAGUS", "Sama", "SAMA", " Bagus ", "Unik"],
            "Emotion": ["Happy", "Happy", "Happy", "Love", "Happy", "Sadness"],
            "Meta": ["x", "y", "z", "z", "x", "u"],
        }
    )


class ProcessingIntegrityTest(unittest.TestCase):
    def test_valid_pipeline_passes_immutability_and_reconciliation_checks(self) -> None:
        frame = sample_frame()
        original = frame.copy(deep=True)

        deduplicated = build_deduplicated_data(frame)
        without_ambiguous = remove_ambiguous_reviews(deduplicated.deduplicated)
        integrity = validate_processing_integrity(
            frame,
            deduplicated,
            without_ambiguous,
        )

        self.assertTrue(integrity["passed"])
        self.assertTrue(all(integrity["checks"].values()))
        self.assertTrue(deduplicated.report["input_unchanged"])
        self.assertTrue(without_ambiguous.report["input_unchanged"])
        self.assertEqual(
            integrity["row_counts"],
            {
                "input": 6,
                "after_exact_deduplication": 5,
                "deduplicated": 4,
                "without_ambiguous": 2,
            },
        )
        pd.testing.assert_frame_equal(frame, original)

    def test_tampered_row_count_is_rejected(self) -> None:
        frame = sample_frame()
        deduplicated = build_deduplicated_data(frame)
        without_ambiguous = remove_ambiguous_reviews(deduplicated.deduplicated)
        broken_report = deepcopy(deduplicated.report)
        broken_report["normalized_merge"]["removed_row_count"] += 1
        broken = DeduplicatedDataResult(
            deduplicated.deduplicated,
            deduplicated.exact_provenance,
            deduplicated.normalized_provenance,
            broken_report,
        )

        with self.assertRaisesRegex(ValueError, "normalized_row_reconciliation"):
            validate_processing_integrity(frame, broken, without_ambiguous)

    def test_invalid_ambiguous_source_position_is_rejected(self) -> None:
        frame = sample_frame()
        deduplicated = build_deduplicated_data(frame)
        without_ambiguous = remove_ambiguous_reviews(deduplicated.deduplicated)
        broken_ambiguous = without_ambiguous.ambiguous.copy()
        broken_ambiguous.loc[broken_ambiguous.index[0], "source_row_position"] = 999
        broken = WithoutAmbiguousResult(
            without_ambiguous.without_ambiguous,
            broken_ambiguous,
            without_ambiguous.report,
        )

        with self.assertRaisesRegex(ValueError, "ambiguous_source_positions"):
            validate_processing_integrity(frame, deduplicated, broken)


if __name__ == "__main__":
    unittest.main()
