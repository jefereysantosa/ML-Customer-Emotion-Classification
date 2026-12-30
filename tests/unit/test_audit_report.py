import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from customer_emotion.data.audit import build_audit_report, write_audit_report


class AuditReportTest(unittest.TestCase):
    def setUp(self) -> None:
        self.frame = pd.DataFrame(
            {
                "Price": pd.Series(["100", "200", None], dtype="object"),
                "Customer Review": pd.Series(["Bagus", None, ""], dtype="object"),
                "Emotion": pd.Series(["Happy", "Love", None], dtype="object"),
                "Category": ["Beauty", "Fashion", "Beauty"],
                "Location": ["Jakarta", None, ""],
                "Customer Rating": [5, 4, None],
            }
        )

    def build_report(self) -> dict:
        return build_audit_report(
            self.frame,
            numeric_columns=["Price"],
            file_metadata={"file_name": "ulasan.csv", "sha256": "abc123"},
        )

    def test_combines_audit_components(self) -> None:
        report = self.build_report()

        self.assertEqual(report["schema_version"], 1)
        self.assertEqual(report["source_file"]["file_name"], "ulasan.csv")
        self.assertEqual(report["structure"]["row_count"], 3)
        self.assertEqual(report["structure"]["missing_values"]["total_null_values"], 5)
        self.assertEqual(report["structure"]["missing_values"]["total_blank_strings"], 2)
        self.assertEqual(report["numeric_ranges"]["columns"]["Price"]["min"], 100.0)
        self.assertEqual(report["numeric_ranges"]["columns"]["Price"]["max"], 200.0)
        self.assertEqual(report["numeric_ranges"]["columns"]["Price"]["mean"], 150.0)
        self.assertEqual(report["emotion_distribution"]["classes"]["Happy"]["count"], 1)
        self.assertEqual(report["emotion_distribution"]["missing_label_count"], 1)
        category = report["metadata_distribution"]["columns"]["Category"]
        self.assertEqual(category["observed_count"], 3)
        self.assertEqual(category["values"][0]["value"], "Beauty")
        self.assertEqual(category["values"][0]["count"], 2)
        association = report["rating_emotion_association"]
        self.assertEqual(association["valid_pair_count"], 2)
        self.assertEqual(association["emotions"]["Happy"]["mean"], 5.0)
        self.assertEqual(association["emotions"]["Love"]["mean"], 4.0)
        self.assertEqual(report["text_lengths"]["valid_review_count"], 1)
        self.assertEqual(report["text_lengths"]["null_review_count"], 1)
        self.assertEqual(report["text_lengths"]["blank_string_count"], 1)
        self.assertEqual(report["text_lengths"]["metrics"]["character_count"]["mean"], 5.0)
        self.assertEqual(report["token_ngrams"]["total_token_count"], 1)
        self.assertEqual(report["token_ngrams"]["ngrams"]["1"][0]["ngram"], "bagus")
        self.assertEqual(report["text_style"]["capitalization"]["uppercase_character_count"], 1)
        self.assertEqual(report["text_style"]["capitalization"]["lowercase_character_count"], 4)
        self.assertEqual(report["slang_short_reviews"]["short_reviews"]["short_review_count"], 1)
        self.assertEqual(report["exact_duplicates"]["duplicate_group_count"], 0)

    def test_writes_json_and_csv_reports_to_nested_directory(self) -> None:
        report = self.build_report()
        with TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory) / "nested" / "audit"

            write_audit_report(report, output_dir)

            json_path = output_dir / "audit_report.json"
            structural_path = output_dir / "structural_audit.csv"
            numeric_path = output_dir / "numeric_range_audit.csv"
            self.assertEqual(json.loads(json_path.read_text(encoding="utf-8")), report)
            structural = pd.read_csv(structural_path)
            numeric = pd.read_csv(numeric_path)
            self.assertEqual(
                list(structural.columns),
                ["column", "data_type", "null_count", "null_percentage", "blank_string_count"],
            )
            review = structural.loc[structural["column"] == "Customer Review"].iloc[0]
            self.assertEqual(review["null_count"], 1)
            self.assertEqual(review["blank_string_count"], 1)
            self.assertEqual(numeric.loc[0, "column"], "Price")
            self.assertEqual(numeric.loc[0, "min"], 100.0)
            self.assertEqual(numeric.loc[0, "max"], 200.0)

    def test_rejects_non_standard_json_numbers(self) -> None:
        report = self.build_report()
        report["numeric_ranges"]["columns"]["Price"]["mean"] = float("nan")
        with TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory) / "audit"

            with self.assertRaises(ValueError):
                write_audit_report(report, output_dir)

            self.assertFalse((output_dir / "audit_report.json").exists())


if __name__ == "__main__":
    unittest.main()
