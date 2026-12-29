from typing import Any

from sklearn.base import BaseEstimator


def calibrate_classifier(
    estimator: BaseEstimator,
    config: dict[str, Any],
) -> BaseEstimator:
    raise NotImplementedError("Implementasi kalibrasi pada data latih: minggu 8.")


def needs_review(confidence: float, threshold: float) -> bool:
    if not 0.0 <= confidence <= 1.0:
        raise ValueError("Confidence harus berada pada rentang 0 sampai 1.")
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("Threshold harus berada pada rentang 0 sampai 1.")
    return confidence < threshold
