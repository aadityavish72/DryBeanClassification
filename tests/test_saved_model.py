"""Unit tests for saved pipeline completeness, metadata versioning, and prediction parity."""

from __future__ import annotations

import unittest

from src.config import FEATURE_COLUMNS
from src.predict import load_metadata, load_model, predict_bean_variety
from src.verify_saved_model import verify_saved_model


class _DummyEstimatorWithoutProba:
    """Minimal estimator without predict_proba to verify graceful fallback."""

    classes_ = ["DERMASON"]

    def predict(self, df):
        return ["DERMASON"] * len(df)


class TestSavedModelPersistence(unittest.TestCase):
    def test_saved_model_parity_and_metadata(self) -> None:
        summary = verify_saved_model()
        self.assertEqual(summary["exact_match_count"], summary["total_test_rows"])
        self.assertLessEqual(summary["max_prob_diff"], 1e-12)

        model = load_model()
        metadata = load_metadata()
        self.assertEqual(list(model.named_steps.keys()), ["preprocessor", "classifier"])
        self.assertEqual(list(model.feature_names_in_), FEATURE_COLUMNS)
        self.assertEqual(len(model.classes_), 7)
        self.assertIn("model_version", metadata)
        self.assertIn("environment", metadata)
        self.assertIn("metrics", metadata)

    def test_predict_gracefully_handles_estimator_without_predict_proba(self) -> None:
        metadata = load_metadata()
        bounds = metadata.get("feature_bounds") or metadata["feature_stats"]
        import pandas as pd

        sample_df = pd.DataFrame(
            [[bounds[c]["median"] for c in FEATURE_COLUMNS]],
            columns=FEATURE_COLUMNS,
        )
        result = predict_bean_variety(_DummyEstimatorWithoutProba(), sample_df)
        self.assertEqual(result["predicted_class"], "DERMASON")
        self.assertFalse(result["supports_probabilities"])
        self.assertIsNone(result["confidence"])
        self.assertEqual(result["probabilities"], [])


if __name__ == "__main__":
    unittest.main()
