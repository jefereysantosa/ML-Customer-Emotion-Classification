from dataclasses import dataclass
from pathlib import Path

import pandas as pd


@dataclass(frozen=True)
class Prediction:
    emotion: str
    confidence: float
    needs_review: bool
    probabilities: dict[str, float] | None = None


class EmotionPredictor:
    @classmethod
    def load(cls, model_directory: str | Path) -> "EmotionPredictor":
        raise NotImplementedError("Implementasi pemuatan MLflow Model: minggu 9.")

    def predict_one(self, review: str) -> Prediction:
        raise NotImplementedError("Implementasi prediksi satu ulasan: minggu 9.")

    def predict_csv(self, frame: pd.DataFrame) -> pd.DataFrame:
        raise NotImplementedError("Implementasi prediksi CSV: minggu 10.")
