import hashlib
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from customer_emotion.data.audit import load_dataset
from customer_emotion.data.variants import (
    build_deduplicated_data,
    remove_ambiguous_reviews,
    validate_processing_integrity,
    write_raw_and_deduplicated,
    write_variant_manifest,
    write_without_ambiguous,
)

ROOT = Path(__file__).resolve().parents[2]
DATASET_PATH = ROOT / "data" / "raw" / "PRDECT-ID Dataset.csv"


def sample_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Customer Review": [
                " Bagus ",
                "BAGUS",
                "Sama",
                "SAMA",
                " Bagus ",
                "Unik",
                None,
            ],
            "Emotion": ["Happy", "Happy", "Happy", "Love", "Happy", "Sadness", "Happy"],
            "Meta": ["x", "y", "z", "z", "x", "u", "n"],
        }
    )


def process(frame: pd.DataFrame):
    deduplicated = build_deduplicated_data(frame)
    without_ambiguous = remove_ambiguous_reviews(deduplicated.deduplicated)
    integrity = validate_processing_integrity(frame, deduplicated, without_ambiguous)
    return deduplicated, without_ambiguous, integrity


class DeterministicPreprocessingTest(unittest.TestCase):
    def test_repeated_processing_has_identical_frames_provenance_and_reports(self) -> None:
        frame = sample_frame()

        first = process(frame)
        second = process(frame)

        for first_result, second_result in zip(first[:2], second[:2], strict=True):
            first_frame = getattr(first_result, "deduplicated", None)
            if first_frame is None:
                first_frame = first_result.without_ambiguous
                second_frame = second_result.without_ambiguous
            else:
                second_frame = second_result.deduplicated
            pd.testing.assert_frame_equal(first_frame, second_frame)
            self.assertEqual(first_result.report, second_result.report)
        pd.testing.assert_frame_equal(first[0].exact_provenance, second[0].exact_provenance)
        pd.testing.assert_frame_equal(
            first[0].normalized_provenance,
            second[0].normalized_provenance,
        )
        pd.testing.assert_frame_equal(first[1].ambiguous, second[1].ambiguous)
        self.assertEqual(first[2], second[2])

    def test_repeated_csv_output_and_manifest_content_are_deterministic(self) -> None:
        def write_run(output_dir: Path) -> dict:
            frame = sample_frame()
            deduplicated = write_raw_and_deduplicated(frame, output_dir)
            without_ambiguous = write_without_ambiguous(
                deduplicated.deduplicated,
                output_dir,
            )
            integrity = validate_processing_integrity(
                frame,
                deduplicated,
                without_ambiguous,
            )
            processing = {
                "deduplication": deduplicated.report,
                "ambiguous_removal": without_ambiguous.report,
                "integrity": integrity,
                "reconciliation_passed": integrity["passed"],
            }
            return write_variant_manifest(output_dir, processing_report=processing)

        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            first_dir = root / "first"
            second_dir = root / "second"

            first_manifest = write_run(first_dir)
            second_manifest = write_run(second_dir)

            for filename in ("raw.csv", "deduplicated.csv", "without_ambiguous.csv"):
                self.assertEqual(
                    hashlib.sha256((first_dir / filename).read_bytes()).hexdigest(),
                    hashlib.sha256((second_dir / filename).read_bytes()).hexdigest(),
                )
            self.assertEqual(
                first_manifest["processing_report"],
                second_manifest["processing_report"],
            )
            self.assertEqual(first_manifest["reconciliation"], second_manifest["reconciliation"])
            for name in ("raw", "deduplicated", "without_ambiguous"):
                first_variant = first_manifest["variants"][name]
                second_variant = second_manifest["variants"][name]
                self.assertEqual(
                    first_variant["file"]["sha256"],
                    second_variant["file"]["sha256"],
                )
                self.assertEqual(
                    {key: value for key, value in first_variant.items() if key != "file"},
                    {key: value for key, value in second_variant.items() if key != "file"},
                )


class OfficialDatasetDeterminismTest(unittest.TestCase):
    @unittest.skipUnless(DATASET_PATH.is_file(), "CSV PRDECT-ID belum tersedia")
    def test_official_dataset_outputs_are_identical_across_two_runs(self) -> None:
        frame = load_dataset(DATASET_PATH)

        first = process(frame)
        second = process(frame)

        self.assertEqual(first[0].report, second[0].report)
        self.assertEqual(first[1].report, second[1].report)
        self.assertEqual(
            first[0].deduplicated.to_csv(index=False),
            second[0].deduplicated.to_csv(index=False),
        )
        self.assertEqual(
            first[1].without_ambiguous.to_csv(index=False),
            second[1].without_ambiguous.to_csv(index=False),
        )
        self.assertEqual(first[0].deduplicated.shape, (5318, 12))
        self.assertEqual(first[1].without_ambiguous.shape, (5261, 12))


if __name__ == "__main__":
    unittest.main()
