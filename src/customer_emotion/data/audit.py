import hashlib
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from customer_emotion.constants import NUMERIC_COLUMNS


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


def build_audit_report(frame: pd.DataFrame) -> dict[str, Any]:
    raise NotImplementedError("Implementasi audit 11 atribut dan EDA: minggu 2.")


def write_audit_report(report: dict[str, Any], output_dir: str | Path) -> None:
    raise NotImplementedError("Implementasi artefak audit: minggu 2.")
