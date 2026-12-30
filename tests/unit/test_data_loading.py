import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from customer_emotion.data.audit import load_dataset


class DatasetLoaderTest(unittest.TestCase):
    def setUp(self) -> None:
        temporary_directory = TemporaryDirectory()
        self.addCleanup(temporary_directory.cleanup)
        self.directory = Path(temporary_directory.name)

    def test_loads_csv_from_path_or_string(self) -> None:
        dataset_path = self.directory / "reviews.csv"
        dataset_path.write_text(
            'Customer Review,Emotion\n"Barang bagus, tidak mengecewakan!",Happy\n',
            encoding="utf-8",
        )

        for source in (dataset_path, str(dataset_path)):
            with self.subTest(source_type=type(source).__name__):
                frame = load_dataset(source)
                self.assertEqual(frame.shape, (1, 2))
                self.assertEqual(
                    frame.loc[0, "Customer Review"],
                    "Barang bagus, tidak mengecewakan!",
                )
                self.assertEqual(frame.loc[0, "Emotion"], "Happy")

    def test_loads_utf8_bom_and_uppercase_extension(self) -> None:
        dataset_path = self.directory / "REVIEWS.CSV"
        content = "Customer Review,Emotion\nSaya suka produknya,Love\n"
        dataset_path.write_bytes(b"\xef\xbb\xbf" + content.encode("utf-8"))

        frame = load_dataset(dataset_path)

        self.assertEqual(list(frame.columns), ["Customer Review", "Emotion"])
        self.assertEqual(frame.loc[0, "Customer Review"], "Saya suka produknya")

    def test_missing_file_is_rejected(self) -> None:
        with self.assertRaisesRegex(FileNotFoundError, "Dataset tidak ditemukan"):
            load_dataset(self.directory / "missing.csv")

    def test_empty_file_is_rejected(self) -> None:
        dataset_path = self.directory / "empty.csv"
        dataset_path.touch()

        with self.assertRaisesRegex(ValueError, "Dataset kosong"):
            load_dataset(dataset_path)

    def test_non_csv_file_is_rejected(self) -> None:
        dataset_path = self.directory / "reviews.txt"
        dataset_path.write_text("Customer Review,Emotion\nBagus,Happy\n", encoding="utf-8")

        with self.assertRaisesRegex(ValueError, "file CSV"):
            load_dataset(dataset_path)

    def test_invalid_utf8_is_rejected(self) -> None:
        dataset_path = self.directory / "invalid.csv"
        dataset_path.write_bytes(b"Customer Review,Emotion\n\xff,Happy\n")

        with self.assertRaisesRegex(ValueError, "UTF-8"):
            load_dataset(dataset_path)


if __name__ == "__main__":
    unittest.main()
