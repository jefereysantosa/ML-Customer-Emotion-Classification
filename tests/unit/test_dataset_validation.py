import unittest
from typing import Any

import pandas as pd

from customer_emotion.constants import EMOTIONS, REQUIRED_COLUMNS
from customer_emotion.data.schema import validate_dataset


class DatasetValidationTest(unittest.TestCase):
    def setUp(self) -> None:
        self.frame = pd.DataFrame(
            [{column: "contoh" for column in REQUIRED_COLUMNS} for _ in EMOTIONS]
        )
        self.frame["Emotion"] = list(EMOTIONS)
        self.config: dict[str, Any] = {
            "dataset": {
                "expected_rows": len(EMOTIONS),
                "labels": list(EMOTIONS),
            }
        }

    def test_valid_dataset_is_accepted(self) -> None:
        self.assertIsNone(validate_dataset(self.frame, self.config))

    def test_missing_column_is_rejected(self) -> None:
        frame = self.frame.drop(columns=["Customer Review"])

        with self.assertRaisesRegex(ValueError, "Customer Review"):
            validate_dataset(frame, self.config)

    def test_unexpected_column_is_rejected(self) -> None:
        frame = self.frame.copy()
        frame["Extra Column"] = "tidak diharapkan"

        with self.assertRaisesRegex(ValueError, "Extra Column"):
            validate_dataset(frame, self.config)

    def test_incorrect_row_count_is_rejected(self) -> None:
        frame = self.frame.iloc[:-1].copy()

        with self.assertRaisesRegex(ValueError, "Jumlah baris dataset 4, seharusnya 5"):
            validate_dataset(frame, self.config)

    def test_unknown_emotion_is_rejected(self) -> None:
        frame = self.frame.copy()
        frame.loc[0, "Emotion"] = "Neutral"

        with self.assertRaisesRegex(ValueError, "Label emosi tidak dikenal.*Neutral"):
            validate_dataset(frame, self.config)

    def test_missing_expected_emotion_is_rejected(self) -> None:
        frame = self.frame.copy()
        frame.loc[0, "Emotion"] = "Love"

        with self.assertRaisesRegex(ValueError, "Label emosi tidak ditemukan.*Happy"):
            validate_dataset(frame, self.config)


if __name__ == "__main__":
    unittest.main()
