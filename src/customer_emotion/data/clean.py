from dataclasses import dataclass
from typing import Any

import pandas as pd


def find_exact_duplicate_groups(frame: pd.DataFrame) -> pd.DataFrame:
    columns = ["duplicate_group_id", "group_size", "row_position"]
    working = frame.reset_index(drop=True)
    duplicate_rows = working.loc[working.duplicated(keep=False)]
    if duplicate_rows.empty:
        return pd.DataFrame(columns=columns)

    grouped = duplicate_rows.groupby(list(working.columns), dropna=False, sort=False)
    position_groups = [
        sorted(int(position) for position in positions)
        for positions in grouped.groups.values()
    ]
    position_groups.sort(key=lambda positions: positions[0])
    records = []
    for group_number, positions in enumerate(position_groups, start=1):
        group_id = f"DG{group_number:04d}"
        for position in positions:
            records.append(
                {
                    "duplicate_group_id": group_id,
                    "group_size": len(positions),
                    "row_position": position,
                }
            )
    return pd.DataFrame(records, columns=columns)


def build_exact_duplicate_audit(frame: pd.DataFrame) -> dict[str, Any]:
    duplicate_groups = find_exact_duplicate_groups(frame)
    groups = [
        {
            "duplicate_group_id": str(group_id),
            "group_size": int(group_rows["group_size"].iloc[0]),
            "row_positions": [int(position) for position in group_rows["row_position"]],
        }
        for group_id, group_rows in duplicate_groups.groupby(
            "duplicate_group_id",
            sort=False,
        )
    ]
    row_count = len(frame)
    duplicate_row_count = len(duplicate_groups)
    redundant_row_count = sum(group["group_size"] - 1 for group in groups)
    return {
        "row_count": row_count,
        "duplicate_group_count": len(groups),
        "duplicate_row_count": duplicate_row_count,
        "duplicate_row_percentage": (
            float(duplicate_row_count / row_count * 100) if row_count else 0.0
        ),
        "redundant_row_count": redundant_row_count,
        "redundant_row_percentage": (
            float(redundant_row_count / row_count * 100) if row_count else 0.0
        ),
        "unique_row_count": row_count - redundant_row_count,
        "largest_group_size": max(
            (group["group_size"] for group in groups),
            default=0,
        ),
        "groups": groups,
    }


@dataclass(frozen=True)
class CleaningResult:
    deduplicated: pd.DataFrame
    without_ambiguous: pd.DataFrame
    ambiguous: pd.DataFrame
    report: dict[str, Any]


def deduplicate_dataset(frame: pd.DataFrame) -> CleaningResult:
    raise NotImplementedError("Implementasi deduplikasi dan himpunan ambigu: minggu 3.")
