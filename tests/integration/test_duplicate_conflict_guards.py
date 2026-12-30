import unittest

import pandas as pd

from customer_emotion.data.variants import (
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


class DuplicateConflictGuardTest(unittest.TestCase):
    def test_valid_pipeline_passes_all_17_checks(self) -> None:
        frame = sample_frame()
        deduplicated = build_deduplicated_data(frame)
        without_ambiguous = remove_ambiguous_reviews(deduplicated.deduplicated)

        integrity = validate_processing_integrity(
            frame,
            deduplicated,
            without_ambiguous,
        )

        self.assertEqual(len(integrity["checks"]), 17)
        self.assertTrue(all(integrity["checks"].values()))

    def test_reintroduced_exact_and_consistent_duplicates_are_rejected(self) -> None:
        frame = sample_frame()
        deduplicated = build_deduplicated_data(frame)
        without_ambiguous = remove_ambiguous_reviews(deduplicated.deduplicated)
        broken = type(deduplicated)(
            pd.concat(
                [deduplicated.deduplicated, deduplicated.deduplicated.iloc[[0]]],
                ignore_index=True,
            ),
            deduplicated.exact_provenance,
            deduplicated.normalized_provenance,
            deduplicated.report,
        )

        with self.assertRaisesRegex(
            ValueError,
            "deduplicated_exact_duplicates_removed.*consistent_normalized_duplicates_removed",
        ):
            validate_processing_integrity(frame, broken, without_ambiguous)

    def test_reintroduced_conflict_is_rejected(self) -> None:
        frame = sample_frame()
        deduplicated = build_deduplicated_data(frame)
        without_ambiguous = remove_ambiguous_reviews(deduplicated.deduplicated)
        broken_frame = pd.concat(
            [without_ambiguous.without_ambiguous, without_ambiguous.ambiguous],
            ignore_index=True,
        )
        broken = WithoutAmbiguousResult(
            broken_frame,
            without_ambiguous.ambiguous,
            without_ambiguous.report,
        )

        with self.assertRaisesRegex(ValueError, "no_remaining_conflicts"):
            validate_processing_integrity(frame, deduplicated, broken)

    def test_incomplete_ambiguous_partition_is_rejected(self) -> None:
        frame = sample_frame()
        deduplicated = build_deduplicated_data(frame)
        without_ambiguous = remove_ambiguous_reviews(deduplicated.deduplicated)
        broken = WithoutAmbiguousResult(
            without_ambiguous.without_ambiguous,
            without_ambiguous.ambiguous.iloc[1:].copy(),
            without_ambiguous.report,
        )

        with self.assertRaisesRegex(ValueError, "ambiguous_partition_complete"):
            validate_processing_integrity(frame, deduplicated, broken)

    def test_nonunique_normalized_review_without_conflict_is_rejected(self) -> None:
        frame = pd.DataFrame(
            {"Customer Review": ["Sama", "SAMA"], "Emotion": ["Happy", None]}
        )
        deduplicated = build_deduplicated_data(frame)
        without_ambiguous = remove_ambiguous_reviews(deduplicated.deduplicated)

        with self.assertRaisesRegex(ValueError, "without_ambiguous_normalized_unique"):
            validate_processing_integrity(frame, deduplicated, without_ambiguous)


if __name__ == "__main__":
    unittest.main()
