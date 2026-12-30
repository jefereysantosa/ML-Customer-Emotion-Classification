import re
from collections import Counter
from collections.abc import Iterable
from typing import Any

import pandas as pd

from customer_emotion.constants import TEXT_COLUMN

_TOKEN_PATTERN = re.compile(r"\w+", re.UNICODE)


def _summarize_lengths(lengths: pd.Series) -> dict[str, int | float | None]:
    if lengths.empty:
        return {
            "count": 0,
            "min": None,
            "p25": None,
            "median": None,
            "p75": None,
            "max": None,
            "mean": None,
        }
    return {
        "count": int(lengths.count()),
        "min": int(lengths.min()),
        "p25": float(lengths.quantile(0.25)),
        "median": float(lengths.median()),
        "p75": float(lengths.quantile(0.75)),
        "max": int(lengths.max()),
        "mean": float(lengths.mean()),
    }


def build_review_length_audit(
    frame: pd.DataFrame,
    text_column: str = TEXT_COLUMN,
) -> dict[str, Any]:
    if text_column not in frame.columns:
        raise ValueError(f"Kolom teks tidak ditemukan: {text_column}")

    reviews = frame[text_column]
    string_mask = reviews.map(lambda value: isinstance(value, str))
    valid_mask = reviews.map(lambda value: isinstance(value, str) and bool(value.strip()))
    valid_reviews = reviews[valid_mask]
    lengths = pd.DataFrame(
        {
            "character_count": valid_reviews.map(len).astype("int64"),
            "word_count": valid_reviews.map(lambda text: len(text.split())).astype("int64"),
            "token_count": valid_reviews.map(
                lambda text: len(_TOKEN_PATTERN.findall(text))
            ).astype("int64"),
        }
    )

    return {
        "row_count": len(frame),
        "valid_review_count": len(valid_reviews),
        "null_review_count": int(reviews.isna().sum()),
        "blank_string_count": int((string_mask & ~valid_mask).sum()),
        "non_string_count": int((reviews.notna() & ~string_mask).sum()),
        "metrics": {
            metric: _summarize_lengths(lengths[metric])
            for metric in ("character_count", "word_count", "token_count")
        },
    }


def build_token_frequency_audit(
    frame: pd.DataFrame,
    text_column: str = TEXT_COLUMN,
    ngram_sizes: Iterable[int] = (1, 2),
    top_n: int = 50,
) -> dict[str, Any]:
    if text_column not in frame.columns:
        raise ValueError(f"Kolom teks tidak ditemukan: {text_column}")
    if top_n < 1:
        raise ValueError("top_n harus lebih besar dari nol.")
    sizes = tuple(dict.fromkeys(ngram_sizes))
    if not sizes or any(size < 1 for size in sizes):
        raise ValueError("Ukuran n-gram harus bilangan positif.")

    reviews = frame[text_column]
    string_mask = reviews.map(lambda value: isinstance(value, str))
    valid_mask = reviews.map(lambda value: isinstance(value, str) and bool(value.strip()))
    valid_reviews = reviews[valid_mask]
    occurrences = {size: Counter() for size in sizes}
    document_counts = {size: Counter() for size in sizes}
    total_token_count = 0

    for review in valid_reviews:
        tokens = [token.casefold() for token in _TOKEN_PATTERN.findall(review)]
        total_token_count += len(tokens)
        for size in sizes:
            review_ngrams = [
                " ".join(tokens[index : index + size])
                for index in range(len(tokens) - size + 1)
            ]
            occurrences[size].update(review_ngrams)
            document_counts[size].update(set(review_ngrams))

    valid_review_count = len(valid_reviews)
    ngram_reports: dict[str, Any] = {}
    ngram_summary: dict[str, Any] = {}
    for size in sizes:
        ranked = sorted(
            occurrences[size].items(),
            key=lambda item: (-item[1], item[0]),
        )[:top_n]
        ngram_reports[str(size)] = [
            {
                "ngram": ngram,
                "count": int(count),
                "document_frequency": int(document_counts[size][ngram]),
                "document_frequency_percentage": (
                    float(document_counts[size][ngram] / valid_review_count * 100)
                    if valid_review_count
                    else 0.0
                ),
            }
            for ngram, count in ranked
        ]
        ngram_summary[str(size)] = {
            "total_occurrences": int(sum(occurrences[size].values())),
            "unique_count": len(occurrences[size]),
        }

    return {
        "row_count": len(frame),
        "valid_review_count": valid_review_count,
        "null_review_count": int(reviews.isna().sum()),
        "blank_string_count": int((string_mask & ~valid_mask).sum()),
        "non_string_count": int((reviews.notna() & ~string_mask).sum()),
        "casefold": True,
        "stopwords_removed": False,
        "stemming": False,
        "ngram_sizes": list(sizes),
        "top_n": top_n,
        "total_token_count": total_token_count,
        "ngram_summary": ngram_summary,
        "ngrams": ngram_reports,
    }
