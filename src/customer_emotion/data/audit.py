from pathlib import Path
from typing import Any

import pandas as pd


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


def build_audit_report(frame: pd.DataFrame) -> dict[str, Any]:
    raise NotImplementedError("Implementasi audit 11 atribut dan EDA: minggu 2.")


def write_audit_report(report: dict[str, Any], output_dir: str | Path) -> None:
    raise NotImplementedError("Implementasi artefak audit: minggu 2.")
