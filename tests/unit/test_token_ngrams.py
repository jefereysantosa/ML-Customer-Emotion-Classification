import unittest

import pandas as pd

from customer_emotion.data.text_audit import build_token_frequency_audit


class TokenFrequencyAuditTest(unittest.TestCase):
    def test_counts_casefolded_unigrams_bigrams_and_document_frequency(self) -> None:
        frame = pd.DataFrame(
            {
                "Customer Review": [
                    "Produk bagus, tidak mengecewakan!",
                    "Produk bagus dan TIDAK mengecewakan",
                    "Bagus bagus",
                    None,
                    " ",
                    123,
                ]
            }
        )

        report = build_token_frequency_audit(frame, top_n=10)

        self.assertEqual(report["valid_review_count"], 3)
        self.assertEqual(report["null_review_count"], 1)
        self.assertEqual(report["blank_string_count"], 1)
        self.assertEqual(report["non_string_count"], 1)
        self.assertEqual(report["total_token_count"], 11)
        self.assertEqual(report["ngram_summary"]["1"]["total_occurrences"], 11)
        self.assertEqual(report["ngram_summary"]["1"]["unique_count"], 5)
        self.assertEqual(report["ngram_summary"]["2"]["total_occurrences"], 8)
        self.assertEqual(report["ngram_summary"]["2"]["unique_count"], 6)
        unigrams = {item["ngram"]: item for item in report["ngrams"]["1"]}
        self.assertEqual(unigrams["bagus"]["count"], 4)
        self.assertEqual(unigrams["bagus"]["document_frequency"], 3)
        self.assertEqual(unigrams["bagus"]["document_frequency_percentage"], 100.0)
        self.assertEqual(unigrams["tidak"]["count"], 2)
        self.assertEqual(unigrams["tidak"]["document_frequency"], 2)
        self.assertAlmostEqual(unigrams["produk"]["document_frequency_percentage"], 200 / 3)
        bigrams = {item["ngram"]: item for item in report["ngrams"]["2"]}
        self.assertEqual(bigrams["produk bagus"]["count"], 2)
        self.assertEqual(bigrams["produk bagus"]["document_frequency"], 2)
        self.assertEqual(bigrams["tidak mengecewakan"]["count"], 2)
        self.assertEqual(bigrams["bagus bagus"]["count"], 1)
        self.assertEqual(bigrams["bagus bagus"]["document_frequency"], 1)

    def test_limits_each_ngram_ranking_deterministically(self) -> None:
        frame = pd.DataFrame({"Customer Review": ["b a", "c a", "a b"]})

        report = build_token_frequency_audit(frame, ngram_sizes=(1,), top_n=2)

        self.assertEqual(len(report["ngrams"]["1"]), 2)
        self.assertEqual(report["ngrams"]["1"][0]["ngram"], "a")
        self.assertEqual(report["ngrams"]["1"][0]["count"], 3)
        self.assertEqual(report["ngrams"]["1"][1]["ngram"], "b")
        self.assertEqual(report["ngrams"]["1"][1]["count"], 2)

    def test_invalid_reviews_produce_empty_frequencies(self) -> None:
        frame = pd.DataFrame({"Customer Review": [None, " ", 123]})

        report = build_token_frequency_audit(frame)

        self.assertEqual(report["valid_review_count"], 0)
        self.assertEqual(report["total_token_count"], 0)
        for ngram_report in report["ngrams"].values():
            self.assertEqual(ngram_report, [])

    def test_invalid_parameters_are_rejected(self) -> None:
        frame = pd.DataFrame({"Customer Review": ["Bagus"]})

        with self.assertRaisesRegex(ValueError, "top_n"):
            build_token_frequency_audit(frame, top_n=0)
        with self.assertRaisesRegex(ValueError, "n-gram"):
            build_token_frequency_audit(frame, ngram_sizes=(0, 1))

    def test_missing_text_column_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "Customer Review"):
            build_token_frequency_audit(pd.DataFrame({"Review": ["Bagus"]}))


if __name__ == "__main__":
    unittest.main()
