from pathlib import Path
from typing import Any

import pandas as pd


def load_dataset(path: str | Path) -> pd.DataFrame:
    raise NotImplementedError("Implementasi pemuatan dan validasi dataset: minggu 1.")


def build_audit_report(frame: pd.DataFrame) -> dict[str, Any]:
    raise NotImplementedError("Implementasi audit 11 atribut dan EDA: minggu 2.")


def write_audit_report(report: dict[str, Any], output_dir: str | Path) -> None:
    raise NotImplementedError("Implementasi artefak audit: minggu 2.")
