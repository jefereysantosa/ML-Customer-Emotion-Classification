from collections.abc import Iterable
from typing import Any

import pandas as pd

from customer_emotion.constants import EMOTIONS, REQUIRED_COLUMNS


def validate_schema(
    frame: pd.DataFrame,
    required_columns: Iterable[str] = REQUIRED_COLUMNS,
) -> None:
    required = set(required_columns)
    actual = set(frame.columns)
    missing = sorted(required - actual)
    if missing:
        raise ValueError(f"Kolom wajib tidak ditemukan: {missing}")
    unexpected = sorted(actual - required)
    if unexpected:
        raise ValueError(f"Kolom di luar skema PRDECT-ID: {unexpected}")


def validate_emotions(
    frame: pd.DataFrame,
    allowed_labels: Iterable[str] = EMOTIONS,
) -> None:
    unknown = sorted(set(frame["Emotion"].dropna()) - set(allowed_labels))
    if unknown:
        raise ValueError(f"Label emosi tidak dikenal: {unknown}")


def validate_dataset(frame: pd.DataFrame, config: dict[str, Any]) -> None:
    dataset_config = config["dataset"]
    validate_schema(frame)

    expected_rows = dataset_config["expected_rows"]
    if len(frame) != expected_rows:
        raise ValueError(f"Jumlah baris dataset {len(frame)}, seharusnya {expected_rows}.")

    expected_labels = tuple(dataset_config["labels"])
    validate_emotions(frame, expected_labels)
    missing_labels = sorted(set(expected_labels) - set(frame["Emotion"].dropna()))
    if missing_labels:
        raise ValueError(f"Label emosi tidak ditemukan: {missing_labels}")
