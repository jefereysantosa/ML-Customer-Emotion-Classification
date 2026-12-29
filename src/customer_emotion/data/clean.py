from dataclasses import dataclass
from typing import Any

import pandas as pd


@dataclass(frozen=True)
class CleaningResult:
    deduplicated: pd.DataFrame
    without_ambiguous: pd.DataFrame
    ambiguous: pd.DataFrame
    report: dict[str, Any]


def deduplicate_dataset(frame: pd.DataFrame) -> CleaningResult:
    raise NotImplementedError("Implementasi deduplikasi dan himpunan ambigu: minggu 3.")
