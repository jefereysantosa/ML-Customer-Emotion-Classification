from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from customer_emotion.constants import TARGET_COLUMN, TEXT_COLUMN
from customer_emotion.data.clean import (
    add_normalized_review,
    build_conflict_audit,
    merge_consistent_normalized_reviews,
    reduce_exact_duplicates,
)


@dataclass(frozen=True)
class DeduplicatedDataResult:
    deduplicated: pd.DataFrame
    exact_provenance: pd.DataFrame
    normalized_provenance: pd.DataFrame
    report: dict[str, Any]


def build_deduplicated_data(
    frame: pd.DataFrame,
    text_column: str = TEXT_COLUMN,
    label_column: str = TARGET_COLUMN,
) -> DeduplicatedDataResult:
    exact = reduce_exact_duplicates(frame)
    normalized = add_normalized_review(exact.deduplicated, text_column)
    merged = merge_consistent_normalized_reviews(normalized, label_column=label_column)
    conflicts = build_conflict_audit(merged.merged, label_column=label_column)
    total_removed_row_count = len(frame) - len(merged.merged)
    reconciliation_passed = (
        exact.report["reconciliation_passed"]
        and merged.report["reconciliation_passed"]
        and len(exact.deduplicated) == merged.report["input_row_count"]
        and len(frame) == len(merged.merged) + total_removed_row_count
    )
    report = {
        "input_row_count": len(frame),
        "after_exact_deduplication_row_count": len(exact.deduplicated),
        "output_row_count": len(merged.merged),
        "total_removed_row_count": total_removed_row_count,
        "exact_duplicates": exact.report,
        "normalized_merge": merged.report,
        "conflicts": conflicts,
        "provenance_scopes": {
            "exact_provenance": "input_row_positions",
            "normalized_provenance": "after_exact_deduplication_row_positions",
        },
        "reconciliation_passed": reconciliation_passed,
    }
    return DeduplicatedDataResult(
        merged.merged,
        exact.provenance,
        merged.provenance,
        report,
    )


def write_raw_and_deduplicated(
    frame: pd.DataFrame,
    output_dir: str | Path,
    text_column: str = TEXT_COLUMN,
    label_column: str = TARGET_COLUMN,
) -> DeduplicatedDataResult:
    result = build_deduplicated_data(frame, text_column, label_column)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_path / "raw.csv", index=False)
    result.deduplicated.to_csv(output_path / "deduplicated.csv", index=False)
    return result
