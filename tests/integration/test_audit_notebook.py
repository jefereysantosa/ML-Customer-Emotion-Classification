import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import yaml

from customer_emotion.constants import EMOTIONS, NUMERIC_COLUMNS, REQUIRED_COLUMNS
from customer_emotion.settings import load_config


class AuditNotebookTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.root = Path(__file__).resolve().parents[2]
        notebook_path = cls.root / "notebooks" / "01_data_audit_eda.ipynb"
        cls.notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
        cls.code_cells = [
            cell for cell in cls.notebook["cells"] if cell["cell_type"] == "code"
        ]

    def test_notebook_is_clean_and_all_code_cells_compile(self) -> None:
        self.assertGreaterEqual(len(self.code_cells), 31)
        for cell in self.notebook["cells"]:
            if cell["cell_type"] == "code":
                self.assertIsNone(cell["execution_count"])
                self.assertEqual(cell["outputs"], [])
        for index, cell in enumerate(self.code_cells, start=1):
            with self.subTest(cell=index):
                compile("".join(cell["source"]), f"notebook-cell-{index}", "exec")

    def test_notebook_runs_end_to_end_with_synthetic_dataset(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            project = Path(temporary_directory) / "project"
            notebooks_dir = project / "notebooks"
            notebooks_dir.mkdir(parents=True)
            (project / "configs").mkdir()
            raw_dir = project / "data" / "raw"
            raw_dir.mkdir(parents=True)
            dataset_path = raw_dir / "PRDECT-ID Dataset.csv"
            frame = pd.DataFrame(
                [{column: "contoh" for column in REQUIRED_COLUMNS} for _ in EMOTIONS]
            )
            frame["Emotion"] = list(EMOTIONS)
            for column in NUMERIC_COLUMNS:
                frame[column] = [1, 2, 3, 4, 5]
            frame.to_csv(dataset_path, index=False)

            config = load_config(self.root / "configs" / "config.yaml")
            config["dataset"]["raw_path"] = "data/raw/PRDECT-ID Dataset.csv"
            config["dataset"]["expected_rows"] = len(frame)
            (project / "configs" / "config.yaml").write_text(
                yaml.safe_dump(config, sort_keys=False, allow_unicode=True),
                encoding="utf-8",
            )

            namespace: dict = {}
            original_directory = Path.cwd()
            original_backend = os.environ.get("MPLBACKEND")
            os.environ["MPLBACKEND"] = "Agg"
            try:
                os.chdir(notebooks_dir)
                for index, cell in enumerate(self.code_cells, start=1):
                    source = "".join(cell["source"])
                    exec(compile(source, f"notebook-cell-{index}", "exec"), namespace)
            finally:
                os.chdir(original_directory)
                if original_backend is None:
                    os.environ.pop("MPLBACKEND", None)
                else:
                    os.environ["MPLBACKEND"] = original_backend

            audit_dir = project / "artifacts" / "audit"
            self.assertTrue((audit_dir / "audit_report.json").is_file())
            self.assertTrue((audit_dir / "structural_audit.csv").is_file())
            self.assertTrue((audit_dir / "short_review_examples.csv").is_file())
            deduplication_summary = pd.read_csv(audit_dir / "deduplication_summary.csv")
            self.assertEqual(deduplication_summary["stage"].tolist()[0], "raw")
            self.assertEqual(deduplication_summary["row_count"].iloc[0], len(frame))
            self.assertEqual(len(namespace["cleaning_integrity"]["checks"]), 17)
            conflict_summary = pd.read_csv(audit_dir / "conflict_group_summary.csv")
            self.assertEqual(len(conflict_summary), 1)
            variant_distribution = pd.read_csv(audit_dir / "emotion_variant_distribution.csv")
            self.assertEqual(len(variant_distribution), 3 * len(EMOTIONS))
            figure_names = (
                "emotion_distribution.png",
                "metadata_distribution.png",
                "rating_emotion_boxplot.png",
                "review_length_distributions.png",
                "top_unigrams.png",
                "emotion_distribution_by_variant.png",
            )
            for figure_name in figure_names:
                figure_path = audit_dir / "figures" / figure_name
                self.assertTrue(figure_path.is_file(), str(figure_path))
                self.assertGreater(figure_path.stat().st_size, 0)
            self.assertEqual(namespace["audit_report"]["structure"]["row_count"], len(frame))
            self.assertEqual(namespace["audit_dir"], audit_dir)
            self.assertIn("dominant_emotion", namespace["eda_key_findings"])


if __name__ == "__main__":
    unittest.main()
