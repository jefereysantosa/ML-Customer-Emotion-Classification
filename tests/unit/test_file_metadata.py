import hashlib
import os
import unittest
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

from customer_emotion.data.audit import inspect_dataset_file


class DatasetFileInspectionTest(unittest.TestCase):
    def setUp(self) -> None:
        temporary_directory = TemporaryDirectory()
        self.addCleanup(temporary_directory.cleanup)
        self.directory = Path(temporary_directory.name)

    def test_returns_file_metadata_from_path_or_string(self) -> None:
        dataset_path = self.directory / "reviews.csv"
        content = b"Customer Review,Emotion\nProduk bagus,Happy\n"
        dataset_path.write_bytes(content)
        timestamp = 1_700_000_000
        os.utime(dataset_path, (timestamp, timestamp))

        for source in (dataset_path, str(dataset_path)):
            with self.subTest(source_type=type(source).__name__):
                metadata = inspect_dataset_file(source)
                self.assertEqual(metadata["file_name"], "reviews.csv")
                self.assertEqual(metadata["file_path"], str(dataset_path))
                self.assertEqual(metadata["size_bytes"], len(content))
                self.assertEqual(metadata["sha256"], hashlib.sha256(content).hexdigest())
                self.assertEqual(
                    metadata["modified_at_utc"],
                    datetime.fromtimestamp(timestamp, UTC).isoformat(),
                )

    def test_hashes_file_larger_than_one_chunk(self) -> None:
        dataset_path = self.directory / "large.csv"
        content = b"a" * (2 * 1024 * 1024 + 1)
        dataset_path.write_bytes(content)

        metadata = inspect_dataset_file(dataset_path)

        self.assertEqual(metadata["size_bytes"], len(content))
        self.assertEqual(metadata["sha256"], hashlib.sha256(content).hexdigest())

    def test_empty_file_has_stable_metadata(self) -> None:
        dataset_path = self.directory / "empty.csv"
        dataset_path.touch()

        metadata = inspect_dataset_file(dataset_path)

        self.assertEqual(metadata["size_bytes"], 0)
        self.assertEqual(metadata["sha256"], hashlib.sha256(b"").hexdigest())

    def test_missing_file_is_rejected(self) -> None:
        with self.assertRaisesRegex(FileNotFoundError, "Dataset tidak ditemukan"):
            inspect_dataset_file(self.directory / "missing.csv")


if __name__ == "__main__":
    unittest.main()
