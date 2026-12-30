import unittest

import pandas as pd

from customer_emotion.data.audit import build_metadata_distribution


class MetadataDistributionTest(unittest.TestCase):
    def test_reports_ranked_values_missing_counts_and_deterministic_ties(self) -> None:
        frame = pd.DataFrame(
            {
                "Category": ["Beauty", "Fashion", "Beauty", None, ""],
                "Location": ["Jakarta", "Jakarta", "Surabaya", "Bandung", None],
            }
        )

        report = build_metadata_distribution(frame)

        self.assertEqual(report["row_count"], 5)
        category = report["columns"]["Category"]
        self.assertEqual(category["null_count"], 1)
        self.assertEqual(category["blank_string_count"], 1)
        self.assertEqual(category["observed_count"], 3)
        self.assertEqual(category["unique_count"], 2)
        self.assertEqual([item["value"] for item in category["values"]], ["Beauty", "Fashion"])
        self.assertAlmostEqual(category["values"][0]["percentage_of_observed"], 200 / 3)
        location = report["columns"]["Location"]
        self.assertEqual(location["null_count"], 1)
        self.assertEqual(location["blank_string_count"], 0)
        self.assertEqual(location["unique_count"], 3)
        self.assertEqual(
            [item["value"] for item in location["values"]],
            ["Jakarta", "Bandung", "Surabaya"],
        )
        self.assertEqual(location["values"][0]["count"], 2)
        self.assertEqual(location["values"][0]["percentage_of_observed"], 50.0)

    def test_empty_frame_has_empty_distributions(self) -> None:
        frame = pd.DataFrame(
            {
                "Category": pd.Series([], dtype="object"),
                "Location": pd.Series([], dtype="object"),
            }
        )

        report = build_metadata_distribution(frame)

        for column_report in report["columns"].values():
            self.assertEqual(column_report["observed_count"], 0)
            self.assertEqual(column_report["unique_count"], 0)
            self.assertEqual(column_report["values"], [])

    def test_missing_metadata_column_is_rejected(self) -> None:
        frame = pd.DataFrame({"Category": ["Beauty"]})

        with self.assertRaisesRegex(ValueError, "Location"):
            build_metadata_distribution(frame)


if __name__ == "__main__":
    unittest.main()
