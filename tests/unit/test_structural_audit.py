import unittest

import pandas as pd

from customer_emotion.data.audit import build_structural_audit


class StructuralAuditTest(unittest.TestCase):
    def test_reports_dtypes_nulls_and_blank_strings(self) -> None:
        frame = pd.DataFrame(
            {
                "id": pd.Series([1, 2, 3, 4], dtype="int64"),
                "review": pd.Series(["Bagus", None, "   ", ""], dtype="object"),
                "rating": pd.Series([5.0, float("nan"), 3.0, 4.0], dtype="float64"),
            }
        )

        report = build_structural_audit(frame)

        self.assertEqual(report["row_count"], 4)
        self.assertEqual(report["column_count"], 3)
        self.assertEqual(
            report["data_types"],
            {"id": "int64", "review": "object", "rating": "float64"},
        )
        missing = report["missing_values"]
        self.assertEqual(missing["total_cells"], 12)
        self.assertEqual(missing["total_null_values"], 2)
        self.assertEqual(missing["total_blank_strings"], 2)
        self.assertEqual(
            missing["columns"]["review"],
            {"null_count": 1, "null_percentage": 25.0, "blank_string_count": 2},
        )
        self.assertEqual(
            missing["columns"]["rating"],
            {"null_count": 1, "null_percentage": 25.0, "blank_string_count": 0},
        )
        self.assertEqual(missing["columns"]["id"]["null_count"], 0)

    def test_empty_frame_has_zero_percentages(self) -> None:
        frame = pd.DataFrame(
            {
                "review": pd.Series([], dtype="object"),
                "rating": pd.Series([], dtype="int64"),
            }
        )

        report = build_structural_audit(frame)

        self.assertEqual(report["row_count"], 0)
        self.assertEqual(report["column_count"], 2)
        self.assertEqual(report["missing_values"]["total_cells"], 0)
        for column_report in report["missing_values"]["columns"].values():
            self.assertEqual(column_report["null_count"], 0)
            self.assertEqual(column_report["null_percentage"], 0.0)
            self.assertEqual(column_report["blank_string_count"], 0)

    def test_complete_frame_has_no_missing_values(self) -> None:
        frame = pd.DataFrame({"review": ["Bagus", "Memuaskan"], "rating": [5, 4]})

        report = build_structural_audit(frame)

        self.assertEqual(report["missing_values"]["total_null_values"], 0)
        self.assertEqual(report["missing_values"]["total_blank_strings"], 0)


if __name__ == "__main__":
    unittest.main()
