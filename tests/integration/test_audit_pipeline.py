import hashlib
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


class AuditPipelineTest(unittest.TestCase):
    def test_run_audit_writes_serialized_reports(self) -> None:
        root = Path(__file__).resolve().parents[2]
        with TemporaryDirectory() as temporary_directory:
            workspace = Path(temporary_directory)
            dataset_path = workspace / "reviews.csv"
            frame = pd.DataFrame(
                [{column: "contoh" for column in REQUIRED_COLUMNS} for _ in EMOTIONS]
            )
            frame["Emotion"] = list(EMOTIONS)
            for column in NUMERIC_COLUMNS:
                frame[column] = [1, 2, 3, 4, 5]
            frame.to_csv(dataset_path, index=False)

            config = load_config(root / "configs" / "config.yaml")
            config["dataset"]["raw_path"] = str(dataset_path)
            config["dataset"]["expected_rows"] = len(frame)
            output_dir = workspace / "configured_audit"
            config["audit"]["output_dir"] = str(output_dir)
            config_path = workspace / "config.yaml"
            config_path.write_text(
                yaml.safe_dump(config, sort_keys=False, allow_unicode=True),
                encoding="utf-8",
            )

            result = subprocess.run(
                [
                    sys.executable,
                    str(root / "scripts" / "run_audit.py"),
                    "--config",
                    str(config_path),
                ],
                cwd=workspace,
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )

            self.assertEqual(result.returncode, 0, result.stderr)
            report_path = output_dir / "audit_report.json"
            self.assertTrue((output_dir / "structural_audit.csv").is_file())
            self.assertTrue((output_dir / "numeric_range_audit.csv").is_file())
            self.assertTrue((output_dir / "emotion_distribution.csv").is_file())
            self.assertTrue((output_dir / "metadata_distribution.csv").is_file())
            self.assertTrue((output_dir / "rating_emotion_summary.csv").is_file())
            self.assertTrue((output_dir / "rating_emotion_distribution.csv").is_file())
            self.assertTrue((output_dir / "review_length_summary.csv").is_file())
            self.assertTrue((output_dir / "token_ngram_frequency.csv").is_file())
            self.assertTrue((output_dir / "text_character_frequencies.csv").is_file())
            self.assertTrue((output_dir / "slang_candidates.csv").is_file())
            self.assertTrue((output_dir / "short_review_examples.csv").is_file())
            self.assertTrue((output_dir / "exact_duplicate_groups.csv").is_file())
            report = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(report["structure"]["row_count"], len(EMOTIONS))
            self.assertEqual(
                report["source_file"]["sha256"],
                hashlib.sha256(dataset_path.read_bytes()).hexdigest(),
            )
            self.assertEqual(set(report["numeric_ranges"]["columns"]), set(NUMERIC_COLUMNS))
            emotion = pd.read_csv(output_dir / "emotion_distribution.csv")
            self.assertEqual(
                list(emotion.columns),
                ["emotion", "count", "percentage_of_labeled"],
            )
            self.assertEqual(emotion["count"].sum(), len(EMOTIONS))
            metadata = pd.read_csv(output_dir / "metadata_distribution.csv")
            self.assertEqual(
                list(metadata.columns),
                ["metadata_column", "value", "count", "percentage_of_observed"],
            )
            self.assertEqual(set(metadata["metadata_column"]), {"Category", "Location"})
            self.assertEqual(metadata["count"].sum(), 2 * len(EMOTIONS))
            rating_summary = pd.read_csv(output_dir / "rating_emotion_summary.csv")
            self.assertEqual(len(rating_summary), len(EMOTIONS))
            self.assertEqual(rating_summary["valid_rating_count"].sum(), len(EMOTIONS))
            self.assertEqual(set(rating_summary["emotion"]), set(EMOTIONS))
            rating_distribution = pd.read_csv(output_dir / "rating_emotion_distribution.csv")
            self.assertEqual(
                list(rating_distribution.columns),
                ["emotion", "rating", "count", "percentage_within_emotion"],
            )
            self.assertEqual(rating_distribution["count"].sum(), len(EMOTIONS))
            length_summary = pd.read_csv(output_dir / "review_length_summary.csv")
            self.assertEqual(
                set(length_summary["metric"]),
                {"character_count", "word_count", "token_count"},
            )
            self.assertEqual(length_summary["count"].sum(), 3 * len(EMOTIONS))
            characters = length_summary.loc[length_summary["metric"] == "character_count"].iloc[0]
            self.assertEqual(characters["min"], 6)
            self.assertEqual(characters["max"], 6)
            ngrams = pd.read_csv(output_dir / "token_ngram_frequency.csv")
            self.assertEqual(
                list(ngrams.columns),
                ["n", "ngram", "count", "document_frequency", "document_frequency_percentage"],
            )
            self.assertEqual(len(ngrams), 1)
            self.assertEqual(ngrams.loc[0, "n"], 1)
            self.assertEqual(ngrams.loc[0, "ngram"], "contoh")
            self.assertEqual(ngrams.loc[0, "count"], len(EMOTIONS))
            self.assertEqual(ngrams.loc[0, "document_frequency"], len(EMOTIONS))
            character_frequencies = pd.read_csv(output_dir / "text_character_frequencies.csv")
            self.assertEqual(
                list(character_frequencies.columns),
                [
                    "group",
                    "character",
                    "codepoint",
                    "unicode_name",
                    "category",
                    "count",
                    "document_frequency",
                ],
            )
            self.assertTrue(character_frequencies.empty)
            self.assertEqual(
                report["text_style"]["capitalization"]["lowercase_character_count"],
                6 * len(EMOTIONS),
            )
            slang = pd.read_csv(output_dir / "slang_candidates.csv")
            self.assertEqual(
                list(slang.columns),
                [
                    "token",
                    "count",
                    "document_frequency",
                    "document_frequency_percentage",
                    "reasons",
                ],
            )
            self.assertTrue(slang.empty)
            short_reviews = pd.read_csv(output_dir / "short_review_examples.csv")
            self.assertEqual(len(short_reviews), len(EMOTIONS))
            self.assertEqual(short_reviews["character_count"].sum(), 6 * len(EMOTIONS))
            self.assertEqual(short_reviews["word_count"].sum(), len(EMOTIONS))
            self.assertTrue(report["slang_short_reviews"]["slang"]["candidate_only"])
            duplicate_groups = pd.read_csv(output_dir / "exact_duplicate_groups.csv")
            self.assertEqual(
                list(duplicate_groups.columns),
                ["duplicate_group_id", "group_size", "row_position"],
            )
            self.assertTrue(duplicate_groups.empty)


if __name__ == "__main__":
    unittest.main()
