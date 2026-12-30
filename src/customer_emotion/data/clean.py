import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from customer_emotion.constants import TARGET_COLUMN, TEXT_COLUMN
from customer_emotion.preprocessing.text import normalize_for_deduplication


def add_normalized_review(
    frame: pd.DataFrame,
    text_column: str = TEXT_COLUMN,
    normalized_column: str = "normalized_review",
) -> pd.DataFrame:
    if text_column not in frame.columns:
        raise ValueError(f"Kolom teks tidak ditemukan: {text_column}")
    if normalized_column in frame.columns:
        raise ValueError(f"Kolom normalisasi sudah ada: {normalized_column}")

    normalized_values = []
    for row_position, value in enumerate(frame[text_column]):
        if pd.isna(value):
            normalized_values.append(pd.NA)
        elif isinstance(value, str):
            normalized_values.append(normalize_for_deduplication(value))
        else:
            raise TypeError(
                f"Teks ulasan harus string atau null pada posisi baris {row_position}."
            )

    result = frame.copy()
    result[normalized_column] = pd.array(normalized_values, dtype="string")
    return result


def find_consistent_normalized_groups(
    frame: pd.DataFrame,
    normalized_column: str = "normalized_review",
    label_column: str = TARGET_COLUMN,
) -> pd.DataFrame:
    columns = [
        "normalized_group_id",
        "normalized_review",
        "label",
        "group_size",
        "row_position",
    ]
    missing_columns = sorted({normalized_column, label_column} - set(frame.columns))
    if missing_columns:
        raise ValueError(f"Kolom pengelompokan tidak ditemukan: {missing_columns}")

    working = frame.reset_index(drop=True)
    candidates = working.loc[working[normalized_column].notna()]
    grouped = candidates.groupby(normalized_column, dropna=False, sort=False)
    consistent_groups = []
    for normalized_review, positions in grouped.groups.items():
        positions = sorted(int(position) for position in positions)
        if len(positions) < 2:
            continue
        labels = working.loc[positions, label_column]
        if labels.isna().any() or labels.nunique(dropna=False) != 1:
            continue
        consistent_groups.append((normalized_review, labels.iloc[0], positions))
    consistent_groups.sort(key=lambda group: group[2][0])

    records = []
    for group_number, (normalized_review, label, positions) in enumerate(
        consistent_groups,
        start=1,
    ):
        for position in positions:
            records.append(
                {
                    "normalized_group_id": f"NG{group_number:04d}",
                    "normalized_review": normalized_review,
                    "label": label,
                    "group_size": len(positions),
                    "row_position": position,
                }
            )
    return pd.DataFrame(records, columns=columns)


def build_consistent_normalized_audit(
    frame: pd.DataFrame,
    normalized_column: str = "normalized_review",
    label_column: str = TARGET_COLUMN,
) -> dict[str, Any]:
    duplicate_groups = find_consistent_normalized_groups(
        frame,
        normalized_column,
        label_column,
    )
    groups = [
        {
            "normalized_group_id": str(group_id),
            "normalized_review": str(group_rows["normalized_review"].iloc[0]),
            "label": str(group_rows["label"].iloc[0]),
            "group_size": int(group_rows["group_size"].iloc[0]),
            "row_positions": [int(position) for position in group_rows["row_position"]],
        }
        for group_id, group_rows in duplicate_groups.groupby(
            "normalized_group_id",
            sort=False,
        )
    ]
    normalized = frame[normalized_column]
    return {
        "normalized_row_count": int(normalized.notna().sum()),
        "unique_normalized_review_count": int(normalized.nunique(dropna=True)),
        "null_normalized_count": int(normalized.isna().sum()),
        "blank_normalized_count": int(normalized.eq("").sum()),
        "consistent_group_count": len(groups),
        "consistent_duplicate_row_count": len(duplicate_groups),
        "redundant_row_count": sum(group["group_size"] - 1 for group in groups),
        "groups": groups,
    }


def find_conflicting_normalized_groups(
    frame: pd.DataFrame,
    normalized_column: str = "normalized_review",
    label_column: str = TARGET_COLUMN,
) -> pd.DataFrame:
    columns = [
        "conflict_group_id",
        "normalized_review",
        "label",
        "group_size",
        "label_count",
        "row_position",
    ]
    missing_columns = sorted({normalized_column, label_column} - set(frame.columns))
    if missing_columns:
        raise ValueError(f"Kolom audit konflik tidak ditemukan: {missing_columns}")

    working = frame.reset_index(drop=True)
    candidates = working.loc[working[normalized_column].notna()]
    grouped = candidates.groupby(normalized_column, dropna=False, sort=False)
    conflicting_groups = []
    for normalized_review, positions in grouped.groups.items():
        positions = sorted(int(position) for position in positions)
        if len(positions) < 2:
            continue
        labels = working.loc[positions, label_column]
        label_count = labels.nunique(dropna=True)
        if label_count < 2:
            continue
        conflicting_groups.append(
            (normalized_review, labels, positions, int(label_count))
        )
    conflicting_groups.sort(key=lambda group: group[2][0])

    records = []
    for group_number, (normalized_review, labels, positions, label_count) in enumerate(
        conflicting_groups,
        start=1,
    ):
        for position in positions:
            records.append(
                {
                    "conflict_group_id": f"CG{group_number:04d}",
                    "normalized_review": normalized_review,
                    "label": labels.loc[position],
                    "group_size": len(positions),
                    "label_count": label_count,
                    "row_position": position,
                }
            )
    return pd.DataFrame(records, columns=columns)


def build_conflict_audit(
    frame: pd.DataFrame,
    normalized_column: str = "normalized_review",
    label_column: str = TARGET_COLUMN,
) -> dict[str, Any]:
    conflict_rows = find_conflicting_normalized_groups(
        frame,
        normalized_column,
        label_column,
    )
    groups = []
    for group_id, group_rows in conflict_rows.groupby("conflict_group_id", sort=False):
        non_null_labels = group_rows["label"].dropna()
        label_counts = {
            str(label): int(count)
            for label, count in sorted(
                non_null_labels.value_counts().items(),
                key=lambda item: str(item[0]),
            )
        }
        groups.append(
            {
                "conflict_group_id": str(group_id),
                "normalized_review": str(group_rows["normalized_review"].iloc[0]),
                "labels": sorted(label_counts),
                "label_count": int(group_rows["label_count"].iloc[0]),
                "label_counts": label_counts,
                "null_label_count": int(group_rows["label"].isna().sum()),
                "group_size": int(group_rows["group_size"].iloc[0]),
                "row_positions": [
                    int(position) for position in group_rows["row_position"]
                ],
            }
        )
    row_count = len(frame)
    return {
        "row_count": row_count,
        "conflict_group_count": len(groups),
        "conflicting_row_count": len(conflict_rows),
        "conflicting_row_percentage": (
            float(len(conflict_rows) / row_count * 100) if row_count else 0.0
        ),
        "groups": groups,
    }


def extract_ambiguous_reviews(
    frame: pd.DataFrame,
    normalized_column: str = "normalized_review",
    label_column: str = TARGET_COLUMN,
) -> pd.DataFrame:
    export_columns = {
        "conflict_group_id",
        "source_row_position",
        "conflict_group_size",
        "conflict_label_count",
    }
    existing_columns = sorted(export_columns & set(frame.columns))
    if existing_columns:
        raise ValueError(f"Kolom metadata ekspor sudah ada: {existing_columns}")

    conflict_rows = find_conflicting_normalized_groups(
        frame,
        normalized_column,
        label_column,
    )
    positions = [int(position) for position in conflict_rows["row_position"]]
    ambiguous = frame.iloc[positions].copy()
    ambiguous.insert(
        0,
        "conflict_label_count",
        conflict_rows["label_count"].to_numpy(),
    )
    ambiguous.insert(
        0,
        "conflict_group_size",
        conflict_rows["group_size"].to_numpy(),
    )
    ambiguous.insert(0, "source_row_position", positions)
    ambiguous.insert(
        0,
        "conflict_group_id",
        conflict_rows["conflict_group_id"].to_numpy(),
    )
    return ambiguous


def validate_conflict_group_count(
    report: dict[str, Any],
    expected_count: int,
) -> None:
    if expected_count < 0:
        raise ValueError("Jumlah kelompok konflik yang diharapkan tidak boleh negatif.")
    actual_count = report["conflict_group_count"]
    if actual_count != expected_count:
        raise ValueError(
            f"Jumlah kelompok konflik {actual_count}, seharusnya {expected_count}. "
            "Periksa versi data dan normalisasi case folding/whitespace."
        )


@dataclass(frozen=True)
class AmbiguousReviewResult:
    reviews: pd.DataFrame
    report: dict[str, Any]


def write_ambiguous_reviews(
    frame: pd.DataFrame,
    output_dir: str | Path,
    normalized_column: str = "normalized_review",
    label_column: str = TARGET_COLUMN,
    expected_conflict_groups: int | None = None,
) -> AmbiguousReviewResult:
    ambiguous = extract_ambiguous_reviews(frame, normalized_column, label_column)
    report = build_conflict_audit(frame, normalized_column, label_column)
    if expected_conflict_groups is not None:
        validate_conflict_group_count(report, expected_conflict_groups)
        report["expected_conflict_group_count"] = expected_conflict_groups
        report["matches_expected_conflict_group_count"] = True

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    ambiguous.to_csv(output_path / "ambiguous_reviews.csv", index=False)
    payload = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    (output_path / "ambiguous_summary.json").write_text(
        f"{payload}\n",
        encoding="utf-8",
    )
    return AmbiguousReviewResult(ambiguous, report)


@dataclass(frozen=True)
class NormalizedMergeResult:
    merged: pd.DataFrame
    provenance: pd.DataFrame
    report: dict[str, Any]


def merge_consistent_normalized_reviews(
    frame: pd.DataFrame,
    normalized_column: str = "normalized_review",
    label_column: str = TARGET_COLUMN,
) -> NormalizedMergeResult:
    audit = build_consistent_normalized_audit(frame, normalized_column, label_column)
    groups_by_retained_position = {
        group["row_positions"][0]: group for group in audit["groups"]
    }
    removed_positions = {
        position
        for group in audit["groups"]
        for position in group["row_positions"][1:]
    }
    retained_positions = [
        position for position in range(len(frame)) if position not in removed_positions
    ]
    merged = frame.iloc[retained_positions].copy()
    provenance_rows = []

    for position in retained_positions:
        group = groups_by_retained_position.get(position)
        source_positions = group["row_positions"] if group else [position]
        normalized_review = (
            group["normalized_review"]
            if group
            else frame.iloc[position][normalized_column]
        )
        provenance_rows.append(
            {
                "retained_row_position": position,
                "source_row_positions": source_positions,
                "removed_row_positions": source_positions[1:],
                "source_row_count": len(source_positions),
                "normalized_group_id": (
                    group["normalized_group_id"] if group else None
                ),
                "normalized_review": normalized_review,
            }
        )

    provenance = pd.DataFrame(
        provenance_rows,
        columns=[
            "retained_row_position",
            "source_row_positions",
            "removed_row_positions",
            "source_row_count",
            "normalized_group_id",
            "normalized_review",
        ],
    )
    source_rows_mapped = int(provenance["source_row_count"].sum())
    removed_row_count = len(removed_positions)
    reconciliation_passed = (
        len(frame) == len(merged) + removed_row_count
        and source_rows_mapped == len(frame)
        and len(provenance) == len(merged)
    )
    report = {
        "input_row_count": len(frame),
        "output_row_count": len(merged),
        "removed_row_count": removed_row_count,
        "merged_group_count": audit["consistent_group_count"],
        "provenance_row_count": len(provenance),
        "source_rows_mapped": source_rows_mapped,
        "reconciliation_passed": reconciliation_passed,
    }
    return NormalizedMergeResult(merged, provenance, report)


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
class ExactDuplicateReductionResult:
    deduplicated: pd.DataFrame
    provenance: pd.DataFrame
    report: dict[str, Any]


def reduce_exact_duplicates(frame: pd.DataFrame) -> ExactDuplicateReductionResult:
    audit = build_exact_duplicate_audit(frame)
    groups_by_retained_position = {
        group["row_positions"][0]: group for group in audit["groups"]
    }
    working = frame.reset_index(drop=True)
    keep_mask = ~working.duplicated(keep="first")
    retained_positions = [int(position) for position in working.index[keep_mask]]
    deduplicated = frame.iloc[retained_positions].copy()
    provenance_rows = []

    for position in retained_positions:
        group = groups_by_retained_position.get(position)
        source_positions = group["row_positions"] if group else [position]
        provenance_rows.append(
            {
                "retained_row_position": position,
                "source_row_positions": source_positions,
                "removed_row_positions": source_positions[1:],
                "source_row_count": len(source_positions),
                "duplicate_group_id": group["duplicate_group_id"] if group else None,
            }
        )

    provenance = pd.DataFrame(
        provenance_rows,
        columns=[
            "retained_row_position",
            "source_row_positions",
            "removed_row_positions",
            "source_row_count",
            "duplicate_group_id",
        ],
    )
    source_rows_mapped = int(provenance["source_row_count"].sum())
    removed_row_count = audit["redundant_row_count"]
    reconciliation_passed = (
        len(frame) == len(deduplicated) + removed_row_count
        and source_rows_mapped == len(frame)
        and len(provenance) == len(deduplicated)
    )
    report = {
        "input_row_count": len(frame),
        "output_row_count": len(deduplicated),
        "removed_row_count": removed_row_count,
        "duplicate_group_count": audit["duplicate_group_count"],
        "provenance_row_count": len(provenance),
        "source_rows_mapped": source_rows_mapped,
        "reconciliation_passed": reconciliation_passed,
    }
    return ExactDuplicateReductionResult(deduplicated, provenance, report)


@dataclass(frozen=True)
class CleaningResult:
    deduplicated: pd.DataFrame
    without_ambiguous: pd.DataFrame
    ambiguous: pd.DataFrame
    report: dict[str, Any]


def deduplicate_dataset(frame: pd.DataFrame) -> CleaningResult:
    raise NotImplementedError("Implementasi deduplikasi dan himpunan ambigu: minggu 3.")
