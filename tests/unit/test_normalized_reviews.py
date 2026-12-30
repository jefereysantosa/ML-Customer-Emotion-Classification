import unittest

import pandas as pd

from customer_emotion.data.clean import add_normalized_review


class NormalizedReviewTest(unittest.TestCase):
    def test_adds_casefolded_whitespace_normalized_keys(self) -> None:
        frame = pd.DataFrame(
            {
                "Customer Review": [
                    "  Barang   BAGUS!\n",
                    "TIDAK   buruk, sangat...",
                    "É  BAGUS",
                    None,
                ]
            },
            index=[10, 11, 12, 13],
        )
        original = frame.copy(deep=True)

        result = add_normalized_review(frame)

        self.assertEqual(result.index.tolist(), [10, 11, 12, 13])
        self.assertEqual(
            result["normalized_review"].iloc[:3].tolist(),
            ["barang bagus!", "tidak buruk, sangat...", "é bagus"],
        )
        self.assertTrue(pd.isna(result["normalized_review"].iloc[3]))
        self.assertEqual(str(result["normalized_review"].dtype), "string")
        self.assertEqual(
            result.loc[10, "Customer Review"],
            "  Barang   BAGUS!\n",
        )
        pd.testing.assert_frame_equal(frame, original)

    def test_distinguishes_blank_strings_from_nulls(self) -> None:
        frame = pd.DataFrame({"Customer Review": ["   ", "", float("nan")]})

        result = add_normalized_review(frame)

        self.assertEqual(result["normalized_review"].iloc[:2].tolist(), ["", ""])
        self.assertTrue(pd.isna(result["normalized_review"].iloc[2]))

    def test_non_string_non_null_value_is_rejected_with_row_position(self) -> None:
        frame = pd.DataFrame({"Customer Review": ["Bagus", 123]})

        with self.assertRaisesRegex(TypeError, "posisi baris 1"):
            add_normalized_review(frame)

    def test_missing_text_column_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "Customer Review"):
            add_normalized_review(pd.DataFrame({"Review": ["Bagus"]}))

    def test_existing_normalized_column_is_not_overwritten(self) -> None:
        frame = pd.DataFrame(
            {"Customer Review": ["Bagus"], "normalized_review": ["jangan ubah"]}
        )

        with self.assertRaisesRegex(ValueError, "sudah ada"):
            add_normalized_review(frame)


if __name__ == "__main__":
    unittest.main()
