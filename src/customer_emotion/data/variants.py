import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from customer_emotion.constants import TARGET_COLUMN, TEXT_COLUMN
from customer_emotion.data.audit import (
    build_emotion_distribution,
    inspect_dataset_file,
    load_dataset,
)
from customer_emotion.data.clean import (
    add_normalized_review,
    build_conflict_audit,
    extract_ambiguous_reviews,
    find_consistent_normalized_groups,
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
    original_frame = frame.copy(deep=True)
    exact = reduce_exact_duplicates(frame)
    normalized = add_normalized_review(exact.deduplicated, text_column)
    merged = merge_consistent_normalized_reviews(normalized, label_column=label_column)
    conflicts = build_conflict_audit(merged.merged, label_column=label_column)
    total_removed_row_count = len(frame) - len(merged.merged)
    input_unchanged = frame.equals(original_frame)
    reconciliation_passed = (
        input_unchanged
        and exact.report["reconciliation_passed"]
        and merged.report["reconciliation_passed"]
        and len(exact.deduplicated) == merged.report["input_row_count"]
        and len(frame) == len(merged.merged) + total_removed_row_count
    )
    report = {
        "input_row_count": len(frame),
        "after_exact_deduplication_row_count": len(exact.deduplicated),
        "output_row_count": len(merged.merged),
        "total_removed_row_count": total_removed_row_count,
        "input_unchanged": input_unchanged,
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


@dataclass(frozen=True)
class WithoutAmbiguousResult:
    without_ambiguous: pd.DataFrame
    ambiguous: pd.DataFrame
    report: dict[str, Any]


def remove_ambiguous_reviews(
    frame: pd.DataFrame,
    normalized_column: str = "normalized_review",
    label_column: str = TARGET_COLUMN,
) -> WithoutAmbiguousResult:
    original_frame = frame.copy(deep=True)
    conflict_report = build_conflict_audit(frame, normalized_column, label_column)
    ambiguous = extract_ambiguous_reviews(frame, normalized_column, label_column)
    removed_positions = {
        int(position) for position in ambiguous["source_row_position"]
    }
    retained_positions = [
        position for position in range(len(frame)) if position not in removed_positions
    ]
    without_ambiguous = frame.iloc[retained_positions].copy()
    output_conflicts = build_conflict_audit(
        without_ambiguous,
        normalized_column,
        label_column,
    )
    reconciliation_passed = (
        frame.equals(original_frame)
        and len(frame) == len(without_ambiguous) + len(ambiguous)
        and output_conflicts["conflict_group_count"] == 0
    )
    report = {
        "input_row_count": len(frame),
        "input_unchanged": frame.equals(original_frame),
        "ambiguous_group_count": conflict_report["conflict_group_count"],
        "removed_row_count": len(ambiguous),
        "output_row_count": len(without_ambiguous),
        "output_conflict_group_count": output_conflicts["conflict_group_count"],
        "source_position_scope": "deduplicated_input_row_positions",
        "reconciliation_passed": reconciliation_passed,
    }
    return WithoutAmbiguousResult(without_ambiguous, ambiguous, report)


def write_without_ambiguous(
    frame: pd.DataFrame,
    output_dir: str | Path,
    normalized_column: str = "normalized_review",
    label_column: str = TARGET_COLUMN,
) -> WithoutAmbiguousResult:
    result = remove_ambiguous_reviews(frame, normalized_column, label_column)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    result.without_ambiguous.to_csv(
        output_path / "without_ambiguous.csv",
        index=False,
    )
    return result


def validate_processing_integrity(
    frame: pd.DataFrame,
    deduplicated: DeduplicatedDataResult,
    without_ambiguous: WithoutAmbiguousResult,
) -> dict[str, Any]:
    deduplication = deduplicated.report
    removal = without_ambiguous.report
    after_exact_rows = deduplication["after_exact_deduplication_row_count"]
    ambiguous_positions = [
        int(position) for position in without_ambiguous.ambiguous["source_row_position"]
    ]
    remaining_consistent_groups = find_consistent_normalized_groups(
        deduplicated.deduplicated
    )
    deduplicated_conflicts = build_conflict_audit(deduplicated.deduplicated)
    expected_ambiguous = extract_ambiguous_reviews(deduplicated.deduplicated)
    expected_ambiguous_positions = sorted(
        int(position) for position in expected_ambiguous["source_row_position"]
    )
    without_normalized = without_ambiguous.without_ambiguous[
        "normalized_review"
    ].dropna()
    output_conflicts = build_conflict_audit(without_ambiguous.without_ambiguous)
    checks = {
        "deduplication_input_unchanged": deduplication["input_unchanged"],
        "ambiguous_removal_input_unchanged": removal["input_unchanged"],
        "deduplication_report_reconciliation": deduplication["reconciliation_passed"],
        "ambiguous_removal_report_reconciliation": removal["reconciliation_passed"],
        "exact_row_reconciliation": (
            len(frame)
            == after_exact_rows + deduplication["exact_duplicates"]["removed_row_count"]
        ),
        "normalized_row_reconciliation": (
            after_exact_rows
            == len(deduplicated.deduplicated)
            + deduplication["normalized_merge"]["removed_row_count"]
        ),
        "ambiguous_row_reconciliation": (
            len(deduplicated.deduplicated)
            == len(without_ambiguous.without_ambiguous)
            + len(without_ambiguous.ambiguous)
        ),
        "exact_provenance_reconciliation": (
            len(deduplicated.exact_provenance) == after_exact_rows
            and int(deduplicated.exact_provenance["source_row_count"].sum()) == len(frame)
        ),
        "normalized_provenance_reconciliation": (
            len(deduplicated.normalized_provenance) == len(deduplicated.deduplicated)
            and int(deduplicated.normalized_provenance["source_row_count"].sum())
            == after_exact_rows
        ),
        "ambiguous_source_positions": (
            len(set(ambiguous_positions)) == len(ambiguous_positions)
            and all(
                0 <= position < len(deduplicated.deduplicated)
                for position in ambiguous_positions
            )
        ),
        "output_row_counts_match_reports": (
            deduplication["output_row_count"] == len(deduplicated.deduplicated)
            and removal["output_row_count"] == len(without_ambiguous.without_ambiguous)
        ),
        "deduplicated_exact_duplicates_removed": not deduplicated.deduplicated.duplicated(
            keep=False
        ).any(),
        "consistent_normalized_duplicates_removed": remaining_consistent_groups.empty,
        "deduplicated_conflicts_match_report": (
            deduplicated_conflicts["conflict_group_count"]
            == deduplication["conflicts"]["conflict_group_count"]
        ),
        "ambiguous_partition_complete": (
            sorted(ambiguous_positions) == expected_ambiguous_positions
        ),
        "without_ambiguous_normalized_unique": not without_normalized.duplicated(
            keep=False
        ).any(),
        "no_remaining_conflicts": (
            removal["output_conflict_group_count"] == 0
            and output_conflicts["conflict_group_count"] == 0
        ),
    }
    failed_checks = [name for name, passed in checks.items() if not passed]
    if failed_checks:
        raise ValueError(f"Integritas processing gagal: {failed_checks}")
    return {
        "passed": True,
        "checks": checks,
        "row_counts": {
            "input": len(frame),
            "after_exact_deduplication": after_exact_rows,
            "deduplicated": len(deduplicated.deduplicated),
            "without_ambiguous": len(without_ambiguous.without_ambiguous),
        },
    }


def write_variant_manifest(
    processed_dir: str | Path,
    source_path: str | Path | None = None,
    processing_report: dict[str, Any] | None = None,
) -> dict[str, Any]:
    processed_path = Path(processed_dir)
    variant_files = {
        "raw": processed_path / "raw.csv",
        "deduplicated": processed_path / "deduplicated.csv",
        "without_ambiguous": processed_path / "without_ambiguous.csv",
    }
    variants = {}
    for name, path in variant_files.items():
        file_metadata = inspect_dataset_file(path)
        frame = load_dataset(path)
        distribution = build_emotion_distribution(frame)
        variants[name] = {
            "file": file_metadata,
            "row_count": len(frame),
            "column_count": len(frame.columns),
            "columns": [str(column) for column in frame.columns],
            "emotion_counts": {
                emotion: class_report["count"]
                for emotion, class_report in distribution["classes"].items()
            },
            "missing_emotion_count": distribution["missing_label_count"],
        }

    raw_rows = variants["raw"]["row_count"]
    deduplicated_rows = variants["deduplicated"]["row_count"]
    without_ambiguous_rows = variants["without_ambiguous"]["row_count"]
    row_count_order_valid = raw_rows >= deduplicated_rows >= without_ambiguous_rows
    processing_reconciliation_passed = (
        True
        if processing_report is None
        else bool(processing_report.get("reconciliation_passed", False))
    )
    manifest = {
        "manifest_version": 1,
        "source_file": inspect_dataset_file(source_path) if source_path else None,
        "processing_rules": {
            "exact_duplicates": "keep_first",
            "normalized_review": ["casefold", "collapse_whitespace"],
            "consistent_normalized_groups": "keep_first",
            "conflicting_normalized_groups": "excluded_from_without_ambiguous",
        },
        "processing_report": processing_report,
        "variants": variants,
        "reconciliation": {
            "raw_rows": raw_rows,
            "deduplicated_rows": deduplicated_rows,
            "without_ambiguous_rows": without_ambiguous_rows,
            "row_count_order_valid": row_count_order_valid,
            "processing_reconciliation_passed": processing_reconciliation_passed,
            "passed": row_count_order_valid and processing_reconciliation_passed,
        },
    }
    payload = json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False)
    (processed_path / "variant_manifest.json").write_text(
        f"{payload}\n",
        encoding="utf-8",
    )
    return manifest
