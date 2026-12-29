import unittest

import pandas as pd

from customer_emotion.constants import EMOTIONS, REQUIRED_COLUMNS
from customer_emotion.data.schema import validate_emotions, validate_schema
from customer_emotion.models.calibration import needs_review


class ProjectContractTest(unittest.TestCase):
    def test_dataset_contract(self) -> None:
        self.assertEqual(len(REQUIRED_COLUMNS), 11)
        self.assertEqual(len(set(REQUIRED_COLUMNS)), 11)
        self.assertEqual(EMOTIONS, ("Happy", "Love", "Anger", "Fear", "Sadness"))

    def test_review_threshold(self) -> None:
        self.assertTrue(needs_review(0.49, 0.5))
        self.assertFalse(needs_review(0.5, 0.5))

    def test_invalid_confidence_and_threshold(self) -> None:
        with self.assertRaises(ValueError):
            needs_review(1.1, 0.5)
        with self.assertRaises(ValueError):
            needs_review(0.5, -0.1)


class SchemaValidationTest(unittest.TestCase):
    def valid_frame(self) -> pd.DataFrame:
        frame = pd.DataFrame([{column: "contoh" for column in REQUIRED_COLUMNS}])
        frame["Emotion"] = "Happy"
        return frame

    def test_valid_schema_and_emotion(self) -> None:
        frame = self.valid_frame()
        validate_schema(frame)
        validate_emotions(frame)

    def test_missing_column_is_rejected(self) -> None:
        frame = self.valid_frame().drop(columns=["Customer Review"])
        with self.assertRaisesRegex(ValueError, "Customer Review"):
            validate_schema(frame)

    def test_unknown_emotion_is_rejected(self) -> None:
        frame = self.valid_frame()
        frame["Emotion"] = "Neutral"
        with self.assertRaisesRegex(ValueError, "Neutral"):
            validate_emotions(frame)


if __name__ == "__main__":
    unittest.main()
