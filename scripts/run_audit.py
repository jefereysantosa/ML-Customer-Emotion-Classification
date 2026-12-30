import argparse
from pathlib import Path

from customer_emotion.data.audit import (
    build_audit_report,
    inspect_dataset_file,
    load_dataset,
    write_audit_report,
)
from customer_emotion.data.schema import validate_dataset
from customer_emotion.settings import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit PRDECT-ID dan simpan artefaknya.")
    parser.add_argument("--config", type=Path, default=Path("configs/config.yaml"))
    args = parser.parse_args()

    config = load_config(args.config)
    dataset_path = config["dataset"]["raw_path"]
    frame = load_dataset(dataset_path)
    validate_dataset(frame, config)
    file_metadata = inspect_dataset_file(dataset_path)
    report = build_audit_report(frame, file_metadata=file_metadata)
    output_dir = Path(config["audit"]["output_dir"])
    write_audit_report(report, output_dir)
    print(f"Audit selesai untuk {len(frame)} observasi. Artefak: {output_dir}")


if __name__ == "__main__":
    main()
