import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest


class ApplicationSmokeTest(unittest.TestCase):
    def test_application_waits_for_final_model(self) -> None:
        root = Path(__file__).resolve().parents[2]
        app = AppTest.from_file(str(root / "app" / "streamlit_app.py"), default_timeout=30)
        app.run()

        self.assertEqual(len(app.exception), 0)
        self.assertEqual(app.title[0].value, "Customer Emotion Classification")
        self.assertTrue(app.button[0].disabled)


if __name__ == "__main__":
    unittest.main()
