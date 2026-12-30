import unittest
from pathlib import Path

from customer_emotion.data.audit import load_dataset
from customer_emotion.data.clean import (
    add_normalized_review,
    build_conflict_audit,
    validate_conflict_group_count,
)
from customer_emotion.data.schema import validate_dataset
from customer_emotion.settings import load_config

ROOT = Path(__file__).resolve().parents[2]
DATASET_PATH = ROOT / "data" / "raw" / "PRDECT-ID Dataset.csv"


class PrdectIdConflictAuditTest(unittest.TestCase):
    @unittest.skipUnless(DATASET_PATH.is_file(), "CSV PRDECT-ID belum tersedia")
    def test_official_dataset_reproduces_27_conflict_groups(self) -> None:
        config = load_config(ROOT / "configs" / "config.yaml")
        frame = load_dataset(DATASET_PATH)
        validate_dataset(frame, config)
        normalized = add_normalized_review(frame)

        report = build_conflict_audit(normalized)

        validate_conflict_group_count(
            report,
            config["deduplication"]["expected_conflict_groups"],
        )
        self.assertEqual(report["conflict_group_count"], 27)
        self.assertEqual(report["row_count"], 5400)


if __name__ == "__main__":
    unittest.main()
