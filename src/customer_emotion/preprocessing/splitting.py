from typing import Any

from sklearn.model_selection import GroupKFold, StratifiedGroupKFold, StratifiedKFold


def build_primary_cv(config: dict[str, Any]) -> StratifiedKFold:
    raise NotImplementedError("Implementasi StratifiedKFold 5-fold: minggu 4.")


def build_conditional_group_cv(
    config: dict[str, Any],
) -> StratifiedGroupKFold | GroupKFold:
    raise NotImplementedError("Group Split hanya diimplementasikan sebagai evaluasi bersyarat.")
