import argparse
from pathlib import Path

from customer_emotion.data.audit import build_audit_report, load_dataset, write_audit_report
from customer_emotion.data.schema import validate_dataset
from customer_emotion.settings import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit PRDECT-ID dan simpan artefaknya.")
    parser.add_argument("--config", type=Path, default=Path("configs/config.yaml"))
    args = parser.parse_args()

    config = load_config(args.config)
    frame = load_dataset(config["dataset"]["raw_path"])
    validate_dataset(frame, config)
    report = build_audit_report(frame)
    write_audit_report(report, "artifacts/audit")


if __name__ == "__main__":
    main()
