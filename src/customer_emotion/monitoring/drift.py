from pathlib import Path
from typing import Any

import pandas as pd


def build_reference_profile(frame: pd.DataFrame) -> dict[str, Any]:
    raise NotImplementedError("Implementasi profil referensi data latih: minggu 11.")


def detect_input_drift(
    frame: pd.DataFrame,
    reference_path: str | Path,
) -> dict[str, Any]:
    raise NotImplementedError("Implementasi deteksi drift masukan: minggu 11.")
