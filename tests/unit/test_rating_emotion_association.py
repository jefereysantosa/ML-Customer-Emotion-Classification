import unittest

import pandas as pd

from customer_emotion.constants import EMOTIONS
from customer_emotion.data.audit import build_rating_emotion_association


class RatingEmotionAssociationTest(unittest.TestCase):
    def test_reports_descriptive_statistics_and_within_emotion_distribution(self) -> None:
        frame = pd.DataFrame(
            {
                "Emotion": ["Happy", "Happy", "Love", "Anger", None],
                "Customer Rating": [5, 4, 5, "bad", 3],
            }
        )

        report = build_rating_emotion_association(frame)

        self.assertEqual(report["rating_column"], "Customer Rating")
        self.assertEqual(report["row_count"], 5)
        self.assertEqual(report["valid_pair_count"], 3)
        self.assertEqual(report["non_numeric_rating_count"], 1)
        self.assertEqual(report["missing_emotion_count"], 1)
        happy = report["emotions"]["Happy"]
        self.assertEqual(happy["row_count"], 2)
        self.assertEqual(happy["valid_rating_count"], 2)
        self.assertEqual(happy["mean"], 4.5)
        self.assertEqual(happy["median"], 4.5)
        self.assertEqual(happy["min"], 4.0)
        self.assertEqual(happy["max"], 5.0)
        self.assertEqual(
            happy["rating_distribution"],
            [
                {"rating": 4.0, "count": 1, "percentage_within_emotion": 50.0},
                {"rating": 5.0, "count": 1, "percentage_within_emotion": 50.0},
            ],
        )
        anger = report["emotions"]["Anger"]
        self.assertEqual(anger["non_numeric_rating_count"], 1)
        self.assertEqual(anger["valid_rating_count"], 0)
        self.assertIsNone(anger["mean"])

    def test_separates_missing_and_non_finite_ratings(self) -> None:
        frame = pd.DataFrame(
            {
                "Emotion": ["Happy", "Happy", "Happy"],
                "Customer Rating": [None, "inf", "-inf"],
            }
        )

        report = build_rating_emotion_association(frame)

        self.assertEqual(report["valid_pair_count"], 0)
        self.assertEqual(report["missing_rating_count"], 1)
        self.assertEqual(report["non_finite_rating_count"], 2)
        happy = report["emotions"]["Happy"]
        self.assertEqual(happy["valid_rating_count"], 0)
        self.assertEqual(happy["non_finite_rating_count"], 2)
        self.assertEqual(happy["rating_distribution"], [])

    def test_empty_frame_has_empty_statistics(self) -> None:
        frame = pd.DataFrame(
            {
                "Emotion": pd.Series([], dtype="object"),
                "Customer Rating": pd.Series([], dtype="object"),
            }
        )

        report = build_rating_emotion_association(frame)

        self.assertEqual(report["row_count"], 0)
        self.assertEqual(report["valid_pair_count"], 0)
        self.assertEqual(set(report["emotions"]), set(EMOTIONS))
        for emotion_report in report["emotions"].values():
            self.assertEqual(emotion_report["valid_rating_count"], 0)
            self.assertIsNone(emotion_report["mean"])
            self.assertEqual(emotion_report["rating_distribution"], [])

    def test_missing_columns_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "Customer Rating"):
            build_rating_emotion_association(pd.DataFrame({"Emotion": ["Happy"]}))

    def test_unknown_emotion_is_rejected(self) -> None:
        frame = pd.DataFrame({"Emotion": ["Neutral"], "Customer Rating": [5]})

        with self.assertRaisesRegex(ValueError, "Neutral"):
            build_rating_emotion_association(frame)


if __name__ == "__main__":
    unittest.main()
