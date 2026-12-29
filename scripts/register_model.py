import argparse
from pathlib import Path

from customer_emotion.models.registry import register_candidate, transition_model_stage
from customer_emotion.settings import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Registrasi kandidat dan transisi manual.")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--stage", default="development")
    parser.add_argument("--config", type=Path, default=Path("configs/config.yaml"))
    args = parser.parse_args()

    config = load_config(args.config)
    version = register_candidate(args.run_id, config)
    if args.stage != "development":
        transition_model_stage(version, args.stage, config)


if __name__ == "__main__":
    main()
