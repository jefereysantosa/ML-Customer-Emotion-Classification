import re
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
