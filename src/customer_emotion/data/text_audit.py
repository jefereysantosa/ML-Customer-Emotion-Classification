import re
import unicodedata
from collections import Counter
from collections.abc import Iterable
from typing import Any

import pandas as pd

from customer_emotion.constants import TEXT_COLUMN

_TOKEN_PATTERN = re.compile(r"\w+", re.UNICODE)
_ELONGATED_PATTERN = re.compile(r"([^\W\d_])\1{2,}", re.UNICODE)
_LAUGHTER_PATTERN = re.compile(r"(?:(?:wk){2,}|(?:ha){2,}|(?:he){2,}|(?:hi){2,})")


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


def extract_review_lengths(
    frame: pd.DataFrame,
    text_column: str = TEXT_COLUMN,
) -> pd.DataFrame:
    if text_column not in frame.columns:
        raise ValueError(f"Kolom teks tidak ditemukan: {text_column}")

    rows = []
    for row_position, review in enumerate(frame[text_column]):
        if not isinstance(review, str) or not review.strip():
            continue
        rows.append(
            {
                "row_position": row_position,
                "character_count": len(review),
                "word_count": len(review.split()),
                "token_count": len(_TOKEN_PATTERN.findall(review)),
            }
        )
    return pd.DataFrame(
        rows,
        columns=["row_position", "character_count", "word_count", "token_count"],
    )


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
    lengths = extract_review_lengths(frame, text_column)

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


def _rank_characters(
    counts: Counter,
    document_counts: Counter,
    top_n: int,
) -> list[dict[str, Any]]:
    ranked = sorted(counts.items(), key=lambda item: (-item[1], ord(item[0])))[:top_n]
    return [
        {
            "character": character,
            "codepoint": f"U+{ord(character):04X}",
            "unicode_name": unicodedata.name(character, "UNKNOWN"),
            "category": unicodedata.category(character),
            "count": int(count),
            "document_frequency": int(document_counts[character]),
        }
        for character, count in ranked
    ]


def build_text_style_audit(
    frame: pd.DataFrame,
    text_column: str = TEXT_COLUMN,
    top_n: int = 30,
) -> dict[str, Any]:
    if text_column not in frame.columns:
        raise ValueError(f"Kolom teks tidak ditemukan: {text_column}")
    if top_n < 1:
        raise ValueError("top_n harus lebih besar dari nol.")

    reviews = frame[text_column]
    string_mask = reviews.map(lambda value: isinstance(value, str))
    valid_mask = reviews.map(lambda value: isinstance(value, str) and bool(value.strip()))
    valid_reviews = reviews[valid_mask]
    non_ascii_counts: Counter = Counter()
    non_ascii_documents: Counter = Counter()
    punctuation_counts: Counter = Counter()
    punctuation_documents: Counter = Counter()
    total_characters = 0
    non_ascii_review_count = 0
    control_character_count = 0
    symbol_character_count = 0
    replacement_character_count = 0
    uppercase_character_count = 0
    lowercase_character_count = 0
    all_uppercase_review_count = 0
    uppercase_token_count = 0
    punctuation_character_count = 0
    reviews_with_punctuation_count = 0
    exclamation_mark_count = 0
    question_mark_count = 0
    ellipsis_count = 0

    for review in valid_reviews:
        total_characters += len(review)
        uppercase_character_count += sum(character.isupper() for character in review)
        lowercase_character_count += sum(character.islower() for character in review)
        all_uppercase_review_count += int(review.isupper())
        uppercase_token_count += sum(
            token.isupper() for token in _TOKEN_PATTERN.findall(review)
        )
        exclamation_mark_count += review.count("!")
        question_mark_count += review.count("?")
        ellipsis_count += review.count("...")
        review_non_ascii = set()
        review_punctuation = set()
        for character in review:
            category = unicodedata.category(character)
            if ord(character) > 127:
                non_ascii_counts[character] += 1
                review_non_ascii.add(character)
            if category.startswith("C"):
                control_character_count += 1
            if category.startswith("S"):
                symbol_character_count += 1
            if character == "\uFFFD":
                replacement_character_count += 1
            if category.startswith("P"):
                punctuation_counts[character] += 1
                punctuation_character_count += 1
                review_punctuation.add(character)
        non_ascii_review_count += int(bool(review_non_ascii))
        reviews_with_punctuation_count += int(bool(review_punctuation))
        non_ascii_documents.update(review_non_ascii)
        punctuation_documents.update(review_punctuation)

    valid_review_count = len(valid_reviews)
    cased_character_count = uppercase_character_count + lowercase_character_count
    return {
        "row_count": len(frame),
        "valid_review_count": valid_review_count,
        "null_review_count": int(reviews.isna().sum()),
        "blank_string_count": int((string_mask & ~valid_mask).sum()),
        "non_string_count": int((reviews.notna() & ~string_mask).sum()),
        "top_n": top_n,
        "characters": {
            "total_characters": total_characters,
            "non_ascii_character_count": int(sum(non_ascii_counts.values())),
            "non_ascii_review_count": non_ascii_review_count,
            "control_character_count": control_character_count,
            "symbol_character_count": symbol_character_count,
            "replacement_character_count": replacement_character_count,
            "non_ascii": _rank_characters(non_ascii_counts, non_ascii_documents, top_n),
        },
        "capitalization": {
            "uppercase_character_count": uppercase_character_count,
            "lowercase_character_count": lowercase_character_count,
            "cased_character_count": cased_character_count,
            "uppercase_ratio": (
                float(uppercase_character_count / cased_character_count * 100)
                if cased_character_count
                else 0.0
            ),
            "all_uppercase_review_count": all_uppercase_review_count,
            "all_uppercase_review_percentage": (
                float(all_uppercase_review_count / valid_review_count * 100)
                if valid_review_count
                else 0.0
            ),
            "uppercase_token_count": uppercase_token_count,
        },
        "punctuation": {
            "punctuation_character_count": punctuation_character_count,
            "reviews_with_punctuation_count": reviews_with_punctuation_count,
            "reviews_with_punctuation_percentage": (
                float(reviews_with_punctuation_count / valid_review_count * 100)
                if valid_review_count
                else 0.0
            ),
            "exclamation_mark_count": exclamation_mark_count,
            "question_mark_count": question_mark_count,
            "ellipsis_count": ellipsis_count,
            "frequencies": _rank_characters(
                punctuation_counts,
                punctuation_documents,
                top_n,
            ),
        },
    }


def _slang_candidate_reasons(token: str, configured_terms: set[str]) -> list[str]:
    reasons = []
    if token in configured_terms:
        reasons.append("configured_slang")
    if _ELONGATED_PATTERN.search(token):
        reasons.append("elongated_repetition")
    if any(character.isalpha() for character in token) and any(
        character.isdigit() for character in token
    ):
        reasons.append("contains_digits")
    letters = [character for character in token if character.isalpha()]
    if letters and not any(vowel in letters for vowel in "aiueo"):
        reasons.append("no_vowel")
    if _LAUGHTER_PATTERN.fullmatch(token):
        reasons.append("laughter")
    return reasons


def build_slang_short_review_audit(
    frame: pd.DataFrame,
    text_column: str = TEXT_COLUMN,
    slang_terms: Iterable[str] = (),
    short_word_threshold: int = 2,
    short_character_threshold: int = 10,
    top_n: int = 50,
    example_limit: int = 20,
) -> dict[str, Any]:
    if text_column not in frame.columns:
        raise ValueError(f"Kolom teks tidak ditemukan: {text_column}")
    if top_n < 1:
        raise ValueError("top_n harus lebih besar dari nol.")
    if short_word_threshold < 0:
        raise ValueError("Ambang kata tidak boleh negatif.")
    if short_character_threshold < 0:
        raise ValueError("Ambang karakter tidak boleh negatif.")
    if example_limit < 0:
        raise ValueError("Batas contoh tidak boleh negatif.")

    reviews = frame[text_column]
    string_mask = reviews.map(lambda value: isinstance(value, str))
    valid_mask = reviews.map(lambda value: isinstance(value, str) and bool(value.strip()))
    valid_reviews = reviews[valid_mask]
    configured_terms = {term.strip().casefold() for term in slang_terms if term.strip()}
    candidate_counts: Counter = Counter()
    candidate_documents: Counter = Counter()
    candidate_reasons: dict[str, set[str]] = {}
    reviews_with_candidate_count = 0
    short_review_count = 0
    short_by_word_count = 0
    short_by_character_count = 0
    empty_after_tokenization_count = 0
    short_examples = []

    for row_position, review in enumerate(reviews):
        if not isinstance(review, str) or not review.strip():
            continue
        tokens = [token.casefold() for token in _TOKEN_PATTERN.findall(review)]
        review_candidates = set()
        for token in tokens:
            reasons = _slang_candidate_reasons(token, configured_terms)
            if reasons:
                candidate_counts[token] += 1
                candidate_reasons.setdefault(token, set()).update(reasons)
                review_candidates.add(token)
        candidate_documents.update(review_candidates)
        reviews_with_candidate_count += int(bool(review_candidates))

        character_count = len(review)
        word_count = len(review.split())
        token_count = len(tokens)
        empty_after_tokenization_count += int(token_count == 0)
        short_by_word = word_count <= short_word_threshold
        short_by_character = character_count <= short_character_threshold
        short_by_word_count += int(short_by_word)
        short_by_character_count += int(short_by_character)
        if short_by_word or short_by_character:
            short_review_count += 1
            short_examples.append(
                {
                    "row_position": row_position,
                    "review": review,
                    "character_count": character_count,
                    "word_count": word_count,
                    "token_count": token_count,
                }
            )

    valid_review_count = len(valid_reviews)
    ranked_candidates = sorted(
        candidate_counts.items(),
        key=lambda item: (-item[1], item[0]),
    )[:top_n]
    candidates = [
        {
            "token": token,
            "count": int(count),
            "document_frequency": int(candidate_documents[token]),
            "document_frequency_percentage": (
                float(candidate_documents[token] / valid_review_count * 100)
                if valid_review_count
                else 0.0
            ),
            "reasons": sorted(candidate_reasons[token]),
        }
        for token, count in ranked_candidates
    ]
    short_examples.sort(
        key=lambda example: (
            example["word_count"],
            example["character_count"],
            example["row_position"],
        )
    )
    return {
        "row_count": len(frame),
        "valid_review_count": valid_review_count,
        "null_review_count": int(reviews.isna().sum()),
        "blank_string_count": int((string_mask & ~valid_mask).sum()),
        "non_string_count": int((reviews.notna() & ~string_mask).sum()),
        "slang": {
            "candidate_only": True,
            "configured_terms": sorted(configured_terms),
            "top_n": top_n,
            "candidate_occurrence_count": int(sum(candidate_counts.values())),
            "unique_candidate_count": len(candidate_counts),
            "reviews_with_candidate_count": reviews_with_candidate_count,
            "reviews_with_candidate_percentage": (
                float(reviews_with_candidate_count / valid_review_count * 100)
                if valid_review_count
                else 0.0
            ),
            "candidates": candidates,
        },
        "short_reviews": {
            "word_threshold": short_word_threshold,
            "character_threshold": short_character_threshold,
            "example_limit": example_limit,
            "short_review_count": short_review_count,
            "short_review_percentage": (
                float(short_review_count / valid_review_count * 100)
                if valid_review_count
                else 0.0
            ),
            "short_by_word_count": short_by_word_count,
            "short_by_character_count": short_by_character_count,
            "empty_after_tokenization_count": empty_after_tokenization_count,
            "examples": short_examples[:example_limit],
        },
    }
