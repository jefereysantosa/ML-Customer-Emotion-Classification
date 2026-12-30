import json
import os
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


class MlflowProjectContractTest(unittest.TestCase):
    def test_audit_and_prepare_accept_config_parameters(self) -> None:
        project = yaml.safe_load((ROOT / "MLproject").read_text(encoding="utf-8"))

        for entry_point in ("audit", "prepare"):
            definition = project["entry_points"][entry_point]
            self.assertEqual(
                definition["parameters"]["config"]["default"],
                "configs/config.yaml",
            )
            self.assertIn("--config {config}", definition["command"])


class MlflowProjectExecutionTest(unittest.TestCase):
    def test_audit_and_prepare_projects_run_end_to_end(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            workspace = Path(temporary_directory)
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
            config["deduplication"]["expected_conflict_groups"] = 0
            config["audit"]["output_dir"] = str(workspace / "audit")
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

            environment = os.environ.copy()
            tracking_path = workspace / "mlflow.db"
            environment["MLFLOW_TRACKING_URI"] = f"sqlite:///{tracking_path}"
            for entry_point in ("audit", "prepare"):
                result = subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "mlflow",
                        "run",
                        str(ROOT),
                        "--entry-point",
                        entry_point,
                        "--env-manager",
                        "local",
                        "-P",
                        f"config={config_path}",
                    ],
                    cwd=workspace,
                    env=environment,
                    capture_output=True,
                    text=True,
                    timeout=120,
                    check=False,
                )
                self.assertEqual(result.returncode, 0, result.stderr)

            audit_report = json.loads(
                (workspace / "audit" / "audit_report.json").read_text()
            )
            self.assertEqual(audit_report["structure"]["row_count"], 6)
            manifest = json.loads(
                (workspace / "processed" / "variant_manifest.json").read_text()
            )
            self.assertEqual(manifest["reconciliation"]["deduplicated_rows"], 5)
            self.assertTrue(manifest["reconciliation"]["passed"])
            self.assertTrue(tracking_path.is_file())


if __name__ == "__main__":
    unittest.main()
