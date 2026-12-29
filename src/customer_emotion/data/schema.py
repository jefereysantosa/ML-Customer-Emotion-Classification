from collections.abc import Iterable

import pandas as pd

from customer_emotion.constants import EMOTIONS, REQUIRED_COLUMNS


def validate_schema(
    frame: pd.DataFrame,
    required_columns: Iterable[str] = REQUIRED_COLUMNS,
) -> None:
    missing = sorted(set(required_columns) - set(frame.columns))
    if missing:
        raise ValueError(f"Kolom wajib tidak ditemukan: {missing}")


def validate_emotions(frame: pd.DataFrame) -> None:
    unknown = sorted(set(frame["Emotion"].dropna()) - set(EMOTIONS))
    if unknown:
        raise ValueError(f"Label emosi tidak dikenal: {unknown}")
