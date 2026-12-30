import unittest
from pathlib import Path

from customer_emotion.settings import load_config


class ProposalConfigTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        root = Path(__file__).resolve().parents[2]
        cls.config = load_config(root / "configs" / "config.yaml")

    def test_dataset_source_and_version(self) -> None:
        dataset = self.config["dataset"]
        source = dataset["source"]
        self.assertEqual(dataset["name"], "PRDECT-ID")
        self.assertEqual(dataset["version"], 1)
        self.assertEqual(source["repository"], "Mendeley Data")
        self.assertEqual(source["dataset_id"], "574v66hf2v")
        self.assertEqual(
            source["landing_page_url"],
            f"https://data.mendeley.com/datasets/{source['dataset_id']}/{dataset['version']}",
        )
        self.assertEqual(
            source["doi"],
            f"10.17632/{source['dataset_id']}.{dataset['version']}",
        )
        self.assertEqual(source["published_date"], "2022-05-19")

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
