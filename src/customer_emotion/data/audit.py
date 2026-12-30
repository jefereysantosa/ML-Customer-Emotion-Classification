import hashlib
import json
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from customer_emotion.constants import (
    CATEGORICAL_METADATA_COLUMNS,
    EMOTIONS,
    NUMERIC_COLUMNS,
    RATING_COLUMN,
    TARGET_COLUMN,
    TEXT_COLUMN,
)
from customer_emotion.data.clean import build_exact_duplicate_audit
from customer_emotion.data.text_audit import (
    build_review_length_audit,
    build_slang_short_review_audit,
    build_text_style_audit,
    build_token_frequency_audit,
)


def load_dataset(path: str | Path) -> pd.DataFrame:
    dataset_path = Path(path)
    if dataset_path.suffix.lower() != ".csv":
        raise ValueError(f"Dataset harus berupa file CSV: {dataset_path}")
    if not dataset_path.is_file():
        raise FileNotFoundError(f"Dataset tidak ditemukan: {dataset_path}")

    try:
        return pd.read_csv(dataset_path, encoding="utf-8-sig")
    except pd.errors.EmptyDataError as error:
        raise ValueError(f"Dataset kosong: {dataset_path}") from error
    except UnicodeDecodeError as error:
        raise ValueError(f"Dataset harus menggunakan encoding UTF-8: {dataset_path}") from error


def inspect_dataset_file(path: str | Path) -> dict[str, Any]:
    dataset_path = Path(path)
    if not dataset_path.is_file():
        raise FileNotFoundError(f"Dataset tidak ditemukan: {dataset_path}")

    digest = hashlib.sha256()
    with dataset_path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)

    stat = dataset_path.stat()
    return {
        "file_name": dataset_path.name,
        "file_path": str(dataset_path),
        "size_bytes": stat.st_size,
        "modified_at_utc": datetime.fromtimestamp(stat.st_mtime, UTC).isoformat(),
        "sha256": digest.hexdigest(),
    }


def build_structural_audit(frame: pd.DataFrame) -> dict[str, Any]:
    row_count = len(frame)
    null_counts = frame.isna().sum()
    column_reports: dict[str, dict[str, int | float]] = {}

    for column in frame.columns:
        null_count = int(null_counts[column])
        blank_string_count = int(
            frame[column]
            .map(lambda value: isinstance(value, str) and not value.strip())
            .sum()
        )
        column_reports[str(column)] = {
            "null_count": null_count,
            "null_percentage": float(null_count / row_count * 100) if row_count else 0.0,
            "blank_string_count": blank_string_count,
        }

    return {
        "row_count": row_count,
        "column_count": len(frame.columns),
        "data_types": {str(column): str(dtype) for column, dtype in frame.dtypes.items()},
        "missing_values": {
            "total_cells": int(frame.size),
            "total_null_values": int(null_counts.sum()),
            "total_blank_strings": sum(
                report["blank_string_count"] for report in column_reports.values()
            ),
            "columns": column_reports,
        },
    }


def build_numeric_range_audit(
    frame: pd.DataFrame,
    numeric_columns: Iterable[str] = NUMERIC_COLUMNS,
) -> dict[str, Any]:
    columns = tuple(numeric_columns)
    missing_columns = sorted(set(columns) - set(frame.columns))
    if missing_columns:
        raise ValueError(f"Kolom numerik tidak ditemukan: {missing_columns}")

    column_reports: dict[str, Any] = {}
    for column in columns:
        original = frame[column]
        numeric = pd.to_numeric(original, errors="coerce")
        numeric_mask = numeric.notna()
        finite_mask = numeric_mask & np.isfinite(numeric)
        finite = numeric[finite_mask]
        column_reports[column] = {
            "missing_count": int(original.isna().sum()),
            "numeric_count": int(numeric_mask.sum()),
            "finite_numeric_count": int(finite_mask.sum()),
            "non_numeric_count": int((original.notna() & numeric.isna()).sum()),
            "non_finite_count": int((numeric_mask & ~finite_mask).sum()),
            "min": float(finite.min()) if not finite.empty else None,
            "max": float(finite.max()) if not finite.empty else None,
            "mean": float(finite.mean()) if not finite.empty else None,
            "median": float(finite.median()) if not finite.empty else None,
        }

    return {"row_count": len(frame), "columns": column_reports}


def build_emotion_distribution(
    frame: pd.DataFrame,
    labels: Iterable[str] = EMOTIONS,
    label_column: str = TARGET_COLUMN,
) -> dict[str, Any]:
    if label_column not in frame.columns:
        raise ValueError(f"Kolom label tidak ditemukan: {label_column}")

    expected_labels = tuple(labels)
    label_series = frame[label_column]
    unexpected_labels = sorted(set(label_series.dropna()) - set(expected_labels))
    if unexpected_labels:
        raise ValueError(f"Label emosi tidak dikenal: {unexpected_labels}")

    counts = label_series.value_counts()
    labeled_rows = int(label_series.notna().sum())
    total_rows = len(frame)
    missing_label_count = int(label_series.isna().sum())
    classes = {}
    for label in expected_labels:
        count = int(counts.get(label, 0))
        classes[label] = {
            "count": count,
            "percentage_of_labeled": float(count / labeled_rows * 100) if labeled_rows else 0.0,
        }

    return {
        "total_rows": total_rows,
        "labeled_rows": labeled_rows,
        "missing_label_count": missing_label_count,
        "missing_label_percentage": (
            float(missing_label_count / total_rows * 100) if total_rows else 0.0
        ),
        "classes": classes,
    }


def build_metadata_distribution(
    frame: pd.DataFrame,
    columns: Iterable[str] = CATEGORICAL_METADATA_COLUMNS,
) -> dict[str, Any]:
    metadata_columns = tuple(columns)
    missing_columns = sorted(set(metadata_columns) - set(frame.columns))
    if missing_columns:
        raise ValueError(f"Kolom metadata tidak ditemukan: {missing_columns}")

    column_reports: dict[str, Any] = {}
    for column in metadata_columns:
        series = frame[column]
        non_null = series.dropna()
        blank_mask = non_null.map(
            lambda value: isinstance(value, str) and not value.strip()
        )
        observed = non_null[~blank_mask]
        observed_count = len(observed)
        counts = observed.value_counts()
        sorted_counts = sorted(
            counts.items(),
            key=lambda item: (-int(item[1]), str(item[0])),
        )
        values = [
            {
                "value": str(value),
                "count": int(count),
                "percentage_of_observed": (
                    float(count / observed_count * 100) if observed_count else 0.0
                ),
            }
            for value, count in sorted_counts
        ]
        column_reports[column] = {
            "null_count": int(series.isna().sum()),
            "blank_string_count": int(blank_mask.sum()),
            "observed_count": observed_count,
            "unique_count": len(counts),
            "values": values,
        }

    return {"row_count": len(frame), "columns": column_reports}


def build_rating_emotion_association(
    frame: pd.DataFrame,
    labels: Iterable[str] = EMOTIONS,
    rating_column: str = RATING_COLUMN,
    label_column: str = TARGET_COLUMN,
) -> dict[str, Any]:
    required_columns = (rating_column, label_column)
    missing_columns = sorted(set(required_columns) - set(frame.columns))
    if missing_columns:
        raise ValueError(f"Kolom asosiasi rating-emosi tidak ditemukan: {missing_columns}")

    expected_labels = tuple(labels)
    label_series = frame[label_column]
    unexpected_labels = sorted(set(label_series.dropna()) - set(expected_labels))
    if unexpected_labels:
        raise ValueError(f"Label emosi tidak dikenal: {unexpected_labels}")

    original_ratings = frame[rating_column]
    numeric_ratings = pd.to_numeric(original_ratings, errors="coerce")
    finite_mask = numeric_ratings.notna() & np.isfinite(numeric_ratings)
    emotion_reports: dict[str, Any] = {}

    for emotion in expected_labels:
        emotion_mask = label_series.eq(emotion)
        emotion_original = original_ratings[emotion_mask]
        emotion_numeric = numeric_ratings[emotion_mask]
        emotion_finite_mask = emotion_numeric.notna() & np.isfinite(emotion_numeric)
        valid_ratings = emotion_numeric[emotion_finite_mask]
        valid_count = len(valid_ratings)
        rating_counts = valid_ratings.value_counts().sort_index()
        distribution = [
            {
                "rating": float(rating),
                "count": int(count),
                "percentage_within_emotion": (
                    float(count / valid_count * 100) if valid_count else 0.0
                ),
            }
            for rating, count in rating_counts.items()
        ]
        emotion_reports[emotion] = {
            "row_count": int(emotion_mask.sum()),
            "valid_rating_count": valid_count,
            "missing_rating_count": int(emotion_original.isna().sum()),
            "non_numeric_rating_count": int(
                (emotion_original.notna() & emotion_numeric.isna()).sum()
            ),
            "non_finite_rating_count": int(
                (emotion_numeric.notna() & ~np.isfinite(emotion_numeric)).sum()
            ),
            "mean": float(valid_ratings.mean()) if valid_count else None,
            "median": float(valid_ratings.median()) if valid_count else None,
            "min": float(valid_ratings.min()) if valid_count else None,
            "max": float(valid_ratings.max()) if valid_count else None,
            "rating_distribution": distribution,
        }

    return {
        "rating_column": rating_column,
        "label_column": label_column,
        "row_count": len(frame),
        "valid_pair_count": int((finite_mask & label_series.notna()).sum()),
        "missing_rating_count": int(original_ratings.isna().sum()),
        "non_numeric_rating_count": int(
            (original_ratings.notna() & numeric_ratings.isna()).sum()
        ),
        "non_finite_rating_count": int(
            (numeric_ratings.notna() & ~np.isfinite(numeric_ratings)).sum()
        ),
        "missing_emotion_count": int(label_series.isna().sum()),
        "emotions": emotion_reports,
    }


def build_audit_report(
    frame: pd.DataFrame,
    numeric_columns: Iterable[str] = NUMERIC_COLUMNS,
    file_metadata: dict[str, Any] | None = None,
    emotion_labels: Iterable[str] = EMOTIONS,
    metadata_columns: Iterable[str] = CATEGORICAL_METADATA_COLUMNS,
    text_column: str = TEXT_COLUMN,
    token_ngram_sizes: Iterable[int] = (1, 2),
    token_top_n: int = 50,
    text_style_top_n: int = 30,
) -> dict[str, Any]:
    emotion_labels = tuple(emotion_labels)
    report: dict[str, Any] = {
        "schema_version": 1,
        "structure": build_structural_audit(frame),
        "numeric_ranges": build_numeric_range_audit(frame, numeric_columns),
        "emotion_distribution": build_emotion_distribution(frame, emotion_labels),
        "metadata_distribution": build_metadata_distribution(frame, metadata_columns),
        "rating_emotion_association": build_rating_emotion_association(frame, emotion_labels),
        "text_lengths": build_review_length_audit(frame, text_column),
        "token_ngrams": build_token_frequency_audit(
            frame,
            text_column,
            token_ngram_sizes,
            token_top_n,
        ),
        "text_style": build_text_style_audit(frame, text_column, text_style_top_n),
        "slang_short_reviews": build_slang_short_review_audit(frame, text_column),
        "exact_duplicates": build_exact_duplicate_audit(frame),
    }
    if file_metadata is not None:
        report["source_file"] = file_metadata
    return report


def write_audit_report(report: dict[str, Any], output_dir: str | Path) -> None:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    (output_path / "audit_report.json").write_text(f"{payload}\n", encoding="utf-8")

    structure = report["structure"]
    structural_rows = [
        {
            "column": column,
            "data_type": structure["data_types"][column],
            **column_report,
        }
        for column, column_report in structure["missing_values"]["columns"].items()
    ]
    numeric_rows = [
        {"column": column, **column_report}
        for column, column_report in report["numeric_ranges"]["columns"].items()
    ]
    emotion_rows = [
        {"emotion": emotion, **class_report}
        for emotion, class_report in report["emotion_distribution"]["classes"].items()
    ]
    metadata_rows = [
        {"metadata_column": column, **value_report}
        for column, column_report in report["metadata_distribution"]["columns"].items()
        for value_report in column_report["values"]
    ]
    length_rows = [
        {"metric": metric, **metric_report}
        for metric, metric_report in report["text_lengths"]["metrics"].items()
    ]
    ngram_rows = [
        {"n": int(size), **ngram_report}
        for size, size_report in report["token_ngrams"]["ngrams"].items()
        for ngram_report in size_report
    ]
    text_style = report["text_style"]
    character_rows = [
        {"group": "non_ascii", **character_report}
        for character_report in text_style["characters"]["non_ascii"]
    ] + [
        {"group": "punctuation", **character_report}
        for character_report in text_style["punctuation"]["frequencies"]
    ]
    slang_short = report["slang_short_reviews"]
    slang_rows = [
        {**candidate, "reasons": ";".join(candidate["reasons"])}
        for candidate in slang_short["slang"]["candidates"]
    ]
    short_rows = slang_short["short_reviews"]["examples"]
    duplicate_rows = [
        {
            "duplicate_group_id": group["duplicate_group_id"],
            "group_size": group["group_size"],
            "row_position": row_position,
        }
        for group in report["exact_duplicates"]["groups"]
        for row_position in group["row_positions"]
    ]
    association = report["rating_emotion_association"]
    rating_summary_rows = [
        {
            "emotion": emotion,
            **{
                key: value
                for key, value in emotion_report.items()
                if key != "rating_distribution"
            },
        }
        for emotion, emotion_report in association["emotions"].items()
    ]
    rating_distribution_rows = [
        {"emotion": emotion, **rating_report}
        for emotion, emotion_report in association["emotions"].items()
        for rating_report in emotion_report["rating_distribution"]
    ]
    pd.DataFrame(structural_rows).to_csv(
        output_path / "structural_audit.csv",
        index=False,
        lineterminator="\n",
    )
    pd.DataFrame(numeric_rows).to_csv(
        output_path / "numeric_range_audit.csv",
        index=False,
        lineterminator="\n",
    )
    pd.DataFrame(emotion_rows).to_csv(
        output_path / "emotion_distribution.csv",
        index=False,
        lineterminator="\n",
    )
    pd.DataFrame(metadata_rows).to_csv(
        output_path / "metadata_distribution.csv",
        index=False,
        lineterminator="\n",
    )
    pd.DataFrame(rating_summary_rows).to_csv(
        output_path / "rating_emotion_summary.csv",
        index=False,
        lineterminator="\n",
    )
    pd.DataFrame(rating_distribution_rows).to_csv(
        output_path / "rating_emotion_distribution.csv",
        index=False,
        lineterminator="\n",
    )
    pd.DataFrame(length_rows).to_csv(
        output_path / "review_length_summary.csv",
        index=False,
        lineterminator="\n",
    )
    pd.DataFrame(ngram_rows).to_csv(
        output_path / "token_ngram_frequency.csv",
        index=False,
        lineterminator="\n",
    )
    pd.DataFrame(
        character_rows,
        columns=[
            "group",
            "character",
            "codepoint",
            "unicode_name",
            "category",
            "count",
            "document_frequency",
        ],
    ).to_csv(
        output_path / "text_character_frequencies.csv",
        index=False,
        lineterminator="\n",
    )
    pd.DataFrame(
        slang_rows,
        columns=[
            "token",
            "count",
            "document_frequency",
            "document_frequency_percentage",
            "reasons",
        ],
    ).to_csv(
        output_path / "slang_candidates.csv",
        index=False,
        lineterminator="\n",
    )
    pd.DataFrame(
        short_rows,
        columns=[
            "row_position",
            "review",
            "character_count",
            "word_count",
            "token_count",
        ],
    ).to_csv(
        output_path / "short_review_examples.csv",
        index=False,
        lineterminator="\n",
    )
    pd.DataFrame(
        duplicate_rows,
        columns=["duplicate_group_id", "group_size", "row_position"],
    ).to_csv(
        output_path / "exact_duplicate_groups.csv",
        index=False,
        lineterminator="\n",
    )
