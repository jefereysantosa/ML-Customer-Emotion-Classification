import unittest
from pathlib import Path

from customer_emotion.settings import load_config


class ProposalConfigTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        root = Path(__file__).resolve().parents[2]
        cls.config = load_config(root / "configs" / "config.yaml")

    def test_primary_validation(self) -> None:
        primary = self.config["validation"]["primary"]
        self.assertEqual(primary["method"], "StratifiedKFold")
        self.assertEqual(primary["n_splits"], 5)
        self.assertEqual(primary["random_state"], 42)
        self.assertFalse(self.config["validation"]["conditional_group"]["enabled"])

    def test_model_selection_contract(self) -> None:
        self.assertEqual(self.config["evaluation"]["selection_metric"], "macro_f1")
        self.assertIn("multinomial_naive_bayes", self.config["models"])
        self.assertIn("logistic_regression", self.config["models"])
        self.assertIn("linear_svm", self.config["models"])

    def test_ablation_contract(self) -> None:
        self.assertEqual(
            self.config["evaluation"]["ablation_variants"],
            ["raw", "deduplicated", "without_ambiguous"],
        )
    def test_monitoring_reference_uses_prepared_training_data(self) -> None:
        reference = Path(self.config["monitoring"]["reference_dataset"])
        self.assertIn(reference.name, {"deduplicated.csv", "without_ambiguous.csv"})


if __name__ == "__main__":
    unittest.main()
