import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from customer_emotion.data.variants import (
    write_raw_and_deduplicated,
    write_variant_manifest,
    write_without_ambiguous,
)


def sample_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Customer Review": [" Bagus ", "BAGUS", "Sama", "SAMA", " Bagus ", "Unik"],
            "Emotion": ["Happy", "Happy", "Happy", "Love", "Happy", "Sadness"],
            "Meta": ["x", "y", "z", "z", "x", "u"],
        }
    )


class VariantManifestTest(unittest.TestCase):
    def test_writes_hashes_dimensions_distributions_and_processing_report(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory) / "processed"
            output_dir.mkdir()
            source_path = output_dir / "source.csv"
            frame = sample_frame()
            frame.to_csv(source_path, index=False)
            deduplicated = write_raw_and_deduplicated(frame, output_dir)
            without_ambiguous = write_without_ambiguous(
                deduplicated.deduplicated,
                output_dir,
            )
            processing_report = {
                "deduplication": deduplicated.report,
                "ambiguous_removal": without_ambiguous.report,
                "reconciliation_passed": True,
            }

            manifest = write_variant_manifest(
                output_dir,
                source_path=source_path,
                processing_report=processing_report,
            )

            manifest_path = output_dir / "variant_manifest.json"
            self.assertEqual(
                json.loads(manifest_path.read_text(encoding="utf-8")),
                manifest,
            )
            self.assertEqual(manifest["manifest_version"], 1)
            self.assertEqual(
                set(manifest["variants"]),
                {"raw", "deduplicated", "without_ambiguous"},
            )
            self.assertEqual(manifest["variants"]["raw"]["row_count"], 6)
            self.assertEqual(manifest["variants"]["deduplicated"]["row_count"], 4)
            self.assertEqual(manifest["variants"]["without_ambiguous"]["row_count"], 2)
            for name in ("raw", "deduplicated", "without_ambiguous"):
                path = output_dir / f"{name}.csv"
                self.assertEqual(
                    manifest["variants"][name]["file"]["sha256"],
                    hashlib.sha256(path.read_bytes()).hexdigest(),
                )
            self.assertEqual(
                manifest["source_file"]["sha256"],
                hashlib.sha256(source_path.read_bytes()).hexdigest(),
            )
            self.assertEqual(
                manifest["variants"]["raw"]["emotion_counts"]["Happy"],
                4,
            )
            self.assertEqual(
                manifest["processing_rules"]["normalized_review"],
                ["casefold", "collapse_whitespace"],
            )
            self.assertTrue(manifest["reconciliation"]["row_count_order_valid"])
            self.assertTrue(manifest["reconciliation"]["passed"])

    def test_missing_variant_is_rejected_before_manifest_is_written(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory)
            sample_frame().to_csv(output_dir / "raw.csv", index=False)

            with self.assertRaises(FileNotFoundError):
                write_variant_manifest(output_dir)

            self.assertFalse((output_dir / "variant_manifest.json").exists())

    def test_empty_variants_have_valid_zero_row_manifest(self) -> None:
        frame = pd.DataFrame(
            {
                "Customer Review": pd.Series([], dtype="object"),
                "Emotion": pd.Series([], dtype="object"),
            }
        )
        with TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory)
            deduplicated = write_raw_and_deduplicated(frame, output_dir)
            write_without_ambiguous(deduplicated.deduplicated, output_dir)

            manifest = write_variant_manifest(output_dir)

            for variant in manifest["variants"].values():
                self.assertEqual(variant["row_count"], 0)
                self.assertTrue(all(count == 0 for count in variant["emotion_counts"].values()))
            self.assertTrue(manifest["reconciliation"]["row_count_order_valid"])
            self.assertTrue(manifest["reconciliation"]["passed"])


if __name__ == "__main__":
    unittest.main()
