import argparse
from pathlib import Path

from customer_emotion.evaluation.runner import run_evaluation


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluasi kandidat sesuai protokol proposal.")
    parser.add_argument("--config", type=Path, default=Path("configs/config.yaml"))
    args = parser.parse_args()
    run_evaluation(args.config)


if __name__ == "__main__":
    main()
