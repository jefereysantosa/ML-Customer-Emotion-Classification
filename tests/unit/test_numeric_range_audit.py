import unittest

import pandas as pd

from customer_emotion.constants import NUMERIC_COLUMNS
from customer_emotion.data.audit import build_numeric_range_audit


class NumericRangeAuditTest(unittest.TestCase):
    def test_reports_ranges_for_all_prdect_id_numeric_columns(self) -> None:
        frame = pd.DataFrame({column: [100, 200, 300, None] for column in NUMERIC_COLUMNS})
        frame["Price"] = pd.Series(["100", "200", "300", None], dtype="object")

        report = build_numeric_range_audit(frame)

        self.assertEqual(report["row_count"], 4)
        self.assertEqual(set(report["columns"]), set(NUMERIC_COLUMNS))
        price = report["columns"]["Price"]
        self.assertEqual(price["missing_count"], 1)
        self.assertEqual(price["numeric_count"], 3)
        self.assertEqual(price["finite_numeric_count"], 3)
        self.assertEqual(price["non_numeric_count"], 0)
        self.assertEqual(price["min"], 100.0)
        self.assertEqual(price["max"], 300.0)
        self.assertEqual(price["mean"], 200.0)
        self.assertEqual(price["median"], 200.0)

    def test_separates_non_numeric_and_non_finite_values(self) -> None:
        frame = pd.DataFrame({"Price": ["100", "bad", None, "inf", "-inf"]})

        report = build_numeric_range_audit(frame, ["Price"])

        price = report["columns"]["Price"]
        self.assertEqual(price["missing_count"], 1)
        self.assertEqual(price["numeric_count"], 3)
        self.assertEqual(price["finite_numeric_count"], 1)
        self.assertEqual(price["non_numeric_count"], 1)
        self.assertEqual(price["non_finite_count"], 2)
        self.assertEqual(price["min"], 100.0)
        self.assertEqual(price["max"], 100.0)
        self.assertEqual(price["mean"], 100.0)
        self.assertEqual(price["median"], 100.0)

    def test_returns_null_statistics_without_finite_numbers(self) -> None:
        frame = pd.DataFrame({"Price": ["bad", None]})

        report = build_numeric_range_audit(frame, ["Price"])

        price = report["columns"]["Price"]
        self.assertEqual(price["numeric_count"], 0)
        self.assertEqual(price["finite_numeric_count"], 0)
        self.assertEqual(price["non_numeric_count"], 1)
        for statistic in ("min", "max", "mean", "median"):
            self.assertIsNone(price[statistic])

    def test_missing_numeric_column_is_rejected(self) -> None:
        frame = pd.DataFrame({"Price": [100]})

        with self.assertRaisesRegex(ValueError, "Customer Rating"):
            build_numeric_range_audit(frame, ["Price", "Customer Rating"])


if __name__ == "__main__":
    unittest.main()
