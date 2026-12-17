"""Streamlit AppTest smoke checks for app.py."""

from __future__ import annotations

from pathlib import Path
import unittest

from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


class TestStreamlitApp(unittest.TestCase):
    def test_initial_render_and_median_prediction(self) -> None:
        at = AppTest.from_file(APP_PATH, default_timeout=20).run()
        self.assertFalse(at.exception)
        self.assertEqual(len(at.tabs), 4)

        at.button[0].click().run()
        self.assertFalse(at.exception)
        self.assertEqual(len(at.error), 0)
        self.assertEqual(len(at.warning), 0)
        self.assertTrue(any("Predicted Variety" in s.value for s in at.success))

    def test_extreme_valid_sample_shows_warning_and_prediction(self) -> None:
        at = AppTest.from_file(APP_PATH, default_timeout=20).run()
        at.text_input(key="input_Area").set_value("254616").run()
        at.text_input(key="input_ConvexArea").set_value("263261").run()
        at.button[0].click().run()

        self.assertFalse(at.exception)
        self.assertEqual(len(at.error), 0)
        self.assertEqual(len(at.warning), 1)
        self.assertTrue(any("Predicted Variety" in s.value for s in at.success))

    def test_invalid_inputs_show_error_and_reset_clears(self) -> None:
        at = AppTest.from_file(APP_PATH, default_timeout=20).run()
        at.text_input(key="input_Area").set_value("").run()
        at.text_input(key="input_Solidity").set_value("1.5").run()
        at.button[0].click().run()

        self.assertFalse(at.exception)
        self.assertEqual(len(at.error), 1)
        self.assertFalse(any("Predicted Variety" in s.value for s in at.success))

        # Click Reset Inputs
        at.button[1].click().run()
        self.assertFalse(at.exception)
        self.assertEqual(len(at.error), 0)
        self.assertEqual(len(at.warning), 0)
        self.assertNotEqual(at.text_input(key="input_Area").value, "")

    def test_eda_and_confusion_matrix_selectors_across_tabs(self) -> None:
        from app import CONFUSION_MATRIX_FILES, EDA_CHARTS

        at = AppTest.from_file(APP_PATH, default_timeout=20).run()
        self.assertFalse(at.exception)
        self.assertEqual(
            [t.label for t in at.tabs],
            [
                "Predict Variety",
                "Dataset & EDA",
                "Model Evaluation & CMs",
                "Project Information",
            ],
        )
        self.assertGreaterEqual(len(at.dataframe), 3)
        self.assertTrue(any("Selected 'Gradient Boosting'" in info.value for info in at.info))

        # Verify every EDA chart option renders without error
        for label in EDA_CHARTS:
            at.selectbox(key="eda_chart_selector").set_value(label).run()
            self.assertFalse(at.exception, f"Exception on EDA chart: {label}")

        # Verify every Confusion Matrix option renders without error
        for model_name in CONFUSION_MATRIX_FILES:
            at.selectbox(key="cm_model_selector").set_value(model_name).run()
            self.assertFalse(at.exception, f"Exception on CM model: {model_name}")


if __name__ == "__main__":
    unittest.main()
