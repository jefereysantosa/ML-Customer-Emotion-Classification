import argparse
from pathlib import Path

from customer_emotion.data.audit import load_dataset
from customer_emotion.data.clean import deduplicate_dataset
from customer_emotion.data.schema import validate_emotions, validate_schema
from customer_emotion.settings import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Bentuk unit analisis dan himpunan ambigu.")
    parser.add_argument("--config", type=Path, default=Path("configs/config.yaml"))
    args = parser.parse_args()

    config = load_config(args.config)
    frame = load_dataset(config["dataset"]["raw_path"])
    validate_schema(frame)
    validate_emotions(frame)
    result = deduplicate_dataset(frame)

    processed_dir = Path("data/processed")
    interim_dir = Path("data/interim")
    processed_dir.mkdir(parents=True, exist_ok=True)
    interim_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(processed_dir / "raw.csv", index=False)
    result.deduplicated.to_csv(processed_dir / "deduplicated.csv", index=False)
    result.without_ambiguous.to_csv(processed_dir / "without_ambiguous.csv", index=False)
    result.ambiguous.to_csv(interim_dir / "ambiguous_reviews.csv", index=False)


if __name__ == "__main__":
    main()
