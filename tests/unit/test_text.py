import unittest

from customer_emotion.preprocessing.text import normalize_for_deduplication, normalize_review


class TextNormalizationTest(unittest.TestCase):
    def test_minimal_normalization_preserves_negation_and_punctuation(self) -> None:
        text = "  Produk   bagus,\ttidak mengecewakan!\n"
        self.assertEqual(normalize_review(text), "Produk bagus, tidak mengecewakan!")

    def test_case_folded_variant(self) -> None:
        self.assertEqual(normalize_review("TIDAK Buruk!", lowercase=True), "tidak buruk!")

    def test_deduplication_uses_casefold_and_whitespace(self) -> None:
        self.assertEqual(normalize_for_deduplication("  Barang   BAGUS!\n"), "barang bagus!")

    def test_unicode_normalization(self) -> None:
        self.assertEqual(normalize_review("Ｋｕａｌｉｔａｓ"), "Kualitas")

    def test_non_string_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            normalize_review(None)


if __name__ == "__main__":
    unittest.main()
