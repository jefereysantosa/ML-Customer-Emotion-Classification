import argparse
import json
from pathlib import Path

from customer_emotion.data.audit import load_dataset
from customer_emotion.data.clean import validate_conflict_group_count
from customer_emotion.data.schema import validate_dataset
from customer_emotion.data.variants import (
    build_deduplicated_data,
    remove_ambiguous_reviews,
    validate_processing_integrity,
    write_variant_manifest,
)
from customer_emotion.settings import load_config


def write_json(payload: dict, path: Path) -> None:
    serialized = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)
    path.write_text(f"{serialized}\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Bentuk unit analisis dan himpunan ambigu.")
    parser.add_argument("--config", type=Path, default=Path("configs/config.yaml"))
    args = parser.parse_args()

    config = load_config(args.config)
    dataset_path = config["dataset"]["raw_path"]
    frame = load_dataset(dataset_path)
    validate_dataset(frame, config)
    deduplicated = build_deduplicated_data(frame)
    expected_conflicts = config["deduplication"]["expected_conflict_groups"]
    validate_conflict_group_count(deduplicated.report["conflicts"], expected_conflicts)
    without_ambiguous = remove_ambiguous_reviews(deduplicated.deduplicated)
    integrity = validate_processing_integrity(frame, deduplicated, without_ambiguous)
    processing = {
        "deduplication": deduplicated.report,
        "ambiguous_removal": without_ambiguous.report,
        "integrity": integrity,
        "reconciliation_passed": integrity["passed"],
    }

    processed_dir = Path(config["preprocessing"]["processed_output_dir"])
    provenance_dir = Path(config["preprocessing"]["provenance_output_dir"])
    ambiguous_path = Path(config["deduplication"]["ambiguous_output_path"])
    processed_dir.mkdir(parents=True, exist_ok=True)
    provenance_dir.mkdir(parents=True, exist_ok=True)
    ambiguous_path.parent.mkdir(parents=True, exist_ok=True)

    frame.to_csv(processed_dir / "raw.csv", index=False)
    deduplicated.deduplicated.to_csv(processed_dir / "deduplicated.csv", index=False)
    without_ambiguous.without_ambiguous.to_csv(
        processed_dir / "without_ambiguous.csv",
        index=False,
    )
    deduplicated.exact_provenance.to_csv(
        provenance_dir / "exact_duplicate_provenance.csv",
        index=False,
    )
    deduplicated.normalized_provenance.to_csv(
        provenance_dir / "normalized_merge_provenance.csv",
        index=False,
    )
    without_ambiguous.ambiguous.to_csv(ambiguous_path, index=False)
    ambiguous_report = dict(deduplicated.report["conflicts"])
    ambiguous_report["expected_conflict_group_count"] = expected_conflicts
    ambiguous_report["matches_expected_conflict_group_count"] = True
    ambiguous_report["source_position_scope"] = "deduplicated_input_row_positions"
    write_json(
        ambiguous_report,
        ambiguous_path.with_name("ambiguous_summary.json"),
    )
    write_json(processing, processed_dir / "preprocessing_report.json")
    write_variant_manifest(
        processed_dir,
        source_path=dataset_path,
        processing_report=processing,
    )
    print(
        f"Preprocessing selesai: raw={len(frame)}, "
        f"deduplicated={len(deduplicated.deduplicated)}, "
        f"without_ambiguous={len(without_ambiguous.without_ambiguous)}."
    )
    print(f"Artefak: {processed_dir}")


if __name__ == "__main__":
    main()
