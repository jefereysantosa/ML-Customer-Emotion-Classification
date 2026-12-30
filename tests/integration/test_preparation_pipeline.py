import json
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import yaml

from customer_emotion.constants import EMOTIONS, NUMERIC_COLUMNS, REQUIRED_COLUMNS
from customer_emotion.settings import load_config

ROOT = Path(__file__).resolve().parents[2]


class PreparationEntrypointTest(unittest.TestCase):
    def build_test_config(self, workspace: Path, expected_conflicts: int = 0) -> Path:
        frame = pd.DataFrame(
            [{column: "contoh" for column in REQUIRED_COLUMNS} for _ in range(6)]
        )
        frame["Customer Review"] = ["Bagus", "BAGUS", "Cinta", "Marah", "Takut", "Sedih"]
        frame["Emotion"] = ["Happy", "Happy", *EMOTIONS[1:]]
        for column in NUMERIC_COLUMNS:
            frame[column] = list(range(1, 7))
        dataset_path = workspace / "reviews.csv"
        frame.to_csv(dataset_path, index=False)

        config = load_config(ROOT / "configs" / "config.yaml")
        config["dataset"]["raw_path"] = str(dataset_path)
        config["dataset"]["expected_rows"] = len(frame)
        config["deduplication"]["expected_conflict_groups"] = expected_conflicts
        config["preprocessing"]["processed_output_dir"] = str(workspace / "processed")
        config["preprocessing"]["provenance_output_dir"] = str(workspace / "provenance")
        config["deduplication"]["ambiguous_output_path"] = str(
            workspace / "interim" / "ambiguous_reviews.csv"
        )
        config_path = workspace / "config.yaml"
        config_path.write_text(
            yaml.safe_dump(config, sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )
        return config_path

    def run_preparation(self, workspace: Path, config_path: Path) -> subprocess.CompletedProcess:
        return subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts" / "prepare_data.py"),
                "--config",
                str(config_path),
            ],
            cwd=workspace,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )

    def test_prepare_data_writes_variants_provenance_reports_and_manifest(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            workspace = Path(temporary_directory)
            config_path = self.build_test_config(workspace)

            result = self.run_preparation(workspace, config_path)

            self.assertEqual(result.returncode, 0, result.stderr)
            processed = workspace / "processed"
            raw = pd.read_csv(processed / "raw.csv")
            deduplicated = pd.read_csv(processed / "deduplicated.csv")
            without_ambiguous = pd.read_csv(processed / "without_ambiguous.csv")
            self.assertEqual(len(raw), 6)
            self.assertEqual(len(deduplicated), 5)
            self.assertEqual(len(without_ambiguous), 5)
            self.assertTrue(pd.read_csv(workspace / "interim" / "ambiguous_reviews.csv").empty)
            provenance = workspace / "provenance"
            self.assertEqual(len(pd.read_csv(provenance / "exact_duplicate_provenance.csv")), 6)
            self.assertEqual(len(pd.read_csv(provenance / "normalized_merge_provenance.csv")), 5)
            processing = json.loads((processed / "preprocessing_report.json").read_text())
            self.assertTrue(processing["integrity"]["passed"])
            self.assertEqual(len(processing["integrity"]["checks"]), 17)
            manifest = json.loads((processed / "variant_manifest.json").read_text())
            self.assertEqual(manifest["reconciliation"]["raw_rows"], 6)
            self.assertEqual(manifest["reconciliation"]["deduplicated_rows"], 5)
            self.assertTrue(manifest["reconciliation"]["passed"])
            summary = json.loads(
                (workspace / "interim" / "ambiguous_summary.json").read_text()
            )
            self.assertEqual(summary["expected_conflict_group_count"], 0)
            self.assertTrue(summary["matches_expected_conflict_group_count"])

    def test_conflict_count_mismatch_fails_before_outputs_are_created(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            workspace = Path(temporary_directory)
            config_path = self.build_test_config(workspace, expected_conflicts=1)

            result = self.run_preparation(workspace, config_path)

            self.assertNotEqual(result.returncode, 0)
            self.assertIn("kelompok konflik 0, seharusnya 1", result.stderr)
            self.assertFalse((workspace / "processed").exists())
            self.assertFalse((workspace / "provenance").exists())
            self.assertFalse((workspace / "interim").exists())


if __name__ == "__main__":
    unittest.main()
