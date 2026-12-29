from pathlib import Path
from typing import Any

import pandas as pd


def build_error_analysis(predictions: pd.DataFrame, config: dict[str, Any]) -> dict[str, Any]:
    raise NotImplementedError("Implementasi confusion matrix dan pasangan kesalahan: minggu 7-8.")


def run_ablation(config_path: str | Path) -> pd.DataFrame:
    raise NotImplementedError("Implementasi ablasi tiga versi data: minggu 8.")
