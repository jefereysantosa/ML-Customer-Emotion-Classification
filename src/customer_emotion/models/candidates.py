from typing import Any

from sklearn.pipeline import Pipeline


def build_candidate(name: str, config: dict[str, Any]) -> Pipeline:
    raise NotImplementedError("Implementasi tiga kandidat TF-IDF: minggu 5-6.")


def get_search_space(name: str, config: dict[str, Any]) -> dict[str, list[Any]]:
    raise NotImplementedError("Implementasi ruang pencarian hyperparameter: minggu 5-6.")
