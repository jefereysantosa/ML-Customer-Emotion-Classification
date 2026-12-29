import argparse
import json
from pathlib import Path

import pandas as pd

from customer_emotion.monitoring.drift import detect_input_drift
from customer_emotion.settings import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Bandingkan masukan baru dengan profil referensi.")
    parser.add_argument("--input-path", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/config.yaml"))
    args = parser.parse_args()

    config = load_config(args.config)
    frame = pd.read_csv(args.input_path)
    report = detect_input_drift(frame, config["monitoring"]["reference_dataset"])
    output_dir = Path("artifacts/monitoring")
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "latest_drift_report.json").open("w", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
