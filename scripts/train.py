import argparse
from pathlib import Path

from customer_emotion.training import run_training


def main() -> None:
    parser = argparse.ArgumentParser(description="Latih baseline dan kandidat dengan MLflow.")
    parser.add_argument("--config", type=Path, default=Path("configs/config.yaml"))
    args = parser.parse_args()
    run_training(args.config)


if __name__ == "__main__":
    main()
