import unittest

import pandas as pd

from customer_emotion.constants import EMOTIONS
from customer_emotion.data.audit import build_emotion_distribution


class EmotionDistributionTest(unittest.TestCase):
    def test_reports_counts_percentages_and_zero_count_classes(self) -> None:
        frame = pd.DataFrame({"Emotion": ["Happy", "Happy", "Love", None]})

        report = build_emotion_distribution(frame)

        self.assertEqual(report["total_rows"], 4)
        self.assertEqual(report["labeled_rows"], 3)
        self.assertEqual(report["missing_label_count"], 1)
        self.assertEqual(report["missing_label_percentage"], 25.0)
        self.assertEqual(set(report["classes"]), set(EMOTIONS))
        self.assertEqual(report["classes"]["Happy"]["count"], 2)
        self.assertAlmostEqual(report["classes"]["Happy"]["percentage_of_labeled"], 200 / 3)
        self.assertEqual(report["classes"]["Love"]["count"], 1)
        self.assertAlmostEqual(report["classes"]["Love"]["percentage_of_labeled"], 100 / 3)
        self.assertEqual(report["classes"]["Anger"]["count"], 0)
        self.assertEqual(report["classes"]["Anger"]["percentage_of_labeled"], 0.0)

    def test_empty_frame_has_zero_percentages(self) -> None:
        frame = pd.DataFrame({"Emotion": pd.Series([], dtype="object")})

        report = build_emotion_distribution(frame)

        self.assertEqual(report["total_rows"], 0)
        self.assertEqual(report["labeled_rows"], 0)
        self.assertEqual(report["missing_label_count"], 0)
        self.assertEqual(report["missing_label_percentage"], 0.0)
        for class_report in report["classes"].values():
            self.assertEqual(class_report["count"], 0)
            self.assertEqual(class_report["percentage_of_labeled"], 0.0)

    def test_unknown_label_is_rejected(self) -> None:
        frame = pd.DataFrame({"Emotion": ["Happy", "Neutral"]})

        with self.assertRaisesRegex(ValueError, "Neutral"):
            build_emotion_distribution(frame)

    def test_missing_label_column_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "Emotion"):
            build_emotion_distribution(pd.DataFrame({"Review": ["Bagus"]}))


if __name__ == "__main__":
    unittest.main()
