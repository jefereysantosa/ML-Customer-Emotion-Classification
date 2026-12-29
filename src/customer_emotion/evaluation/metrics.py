from typing import Any

import numpy as np
import pandas as pd


def calculate_classification_metrics(
    y_true: pd.Series | np.ndarray,
    y_pred: pd.Series | np.ndarray,
    y_probability: pd.DataFrame | np.ndarray | None = None,
) -> dict[str, Any]:
    raise NotImplementedError("Implementasi Macro-F1 dan diagnostik: minggu 7.")


def save_out_of_fold_predictions(
    predictions: pd.DataFrame,
    output_path: str,
) -> None:
    raise NotImplementedError("Implementasi penyimpanan prediksi out-of-fold: minggu 7.")
