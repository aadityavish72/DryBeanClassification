"""Unit tests for input validation and model inference in src/predict.py."""

from __future__ import annotations

import unittest

from src.config import FEATURE_COLUMNS
from src.predict import (
    get_default_input_strings,
    load_metadata,
    load_model,
    predict_bean_variety,
    validate_inputs,
)


class TestPredictValidationAndInference(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.model = load_model()
        cls.metadata = load_metadata()
        cls.feature_stats = cls.metadata.get("feature_bounds") or cls.metadata["feature_stats"]
        cls.defaults = get_default_input_strings(cls.feature_stats)

    def test_valid_training_medians_predict_cleanly(self) -> None:
        ordered_df, errors, warnings = validate_inputs(self.defaults, self.feature_stats)
        self.assertIsNotNone(ordered_df)
        self.assertEqual(errors, [])
        self.assertEqual(warnings, [])
        self.assertEqual(list(ordered_df.columns), FEATURE_COLUMNS)

        result = predict_bean_variety(self.model, ordered_df)
        self.assertIn(result["predicted_class"], self.metadata["class_labels"])
        self.assertEqual(len(result["probabilities"]), 7)
        total_prob = sum(item["Probability"] for item in result["probabilities"])
        self.assertAlmostEqual(total_prob, 1.0, places=5)

    def test_predictions_for_all_seven_bean_classes(self) -> None:
        from src.preprocessing import load_features_and_target, split_dataset

        X, y, _ = load_features_and_target()
        _, X_test, _, y_test = split_dataset(X, y)

        predicted_classes = set()
        for cls_name in self.metadata["class_labels"]:
            idx = y_test[y_test == cls_name].index[0]
            raw_row = {col: str(X_test.loc[idx, col]) for col in FEATURE_COLUMNS}
            ordered_df, errors, _ = validate_inputs(raw_row, self.feature_stats)
            self.assertIsNotNone(ordered_df, f"Validation failed for real {cls_name} row: {errors}")
            self.assertEqual(errors, [])

            result = predict_bean_variety(self.model, ordered_df)
            self.assertTrue(result["supports_probabilities"])
            self.assertEqual(len(result["probabilities"]), 7)
            self.assertAlmostEqual(
                sum(p["Probability"] for p in result["probabilities"]),
                1.0,
                places=5,
            )
            predicted_classes.add(result["predicted_class"])

        self.assertEqual(sorted(predicted_classes), sorted(self.metadata["class_labels"]))

    def test_extreme_valid_sample_warns_without_blocking(self) -> None:
        extreme = dict(self.defaults)
        extreme["Area"] = "254616"
        extreme["ConvexArea"] = "263261"
        ordered_df, errors, warnings = validate_inputs(extreme, self.feature_stats)
        self.assertIsNotNone(ordered_df)
        self.assertEqual(errors, [])
        self.assertEqual(len(warnings), 2)

        result = predict_bean_variety(self.model, ordered_df)
        self.assertIn(result["predicted_class"], self.metadata["class_labels"])

    def test_missing_non_numeric_and_non_finite_rejected(self) -> None:
        bad = dict(self.defaults)
        bad["Area"] = ""
        bad["Perimeter"] = None
        bad["MajorAxisLength"] = "not-a-number"
        bad["MinorAxisLength"] = "nan"
        bad["EquivDiameter"] = "inf"

        ordered_df, errors, warnings = validate_inputs(bad, self.feature_stats)
        self.assertIsNone(ordered_df)
        self.assertEqual(warnings, [])
        self.assertEqual(len(errors), 5)

    def test_physical_bound_and_consistency_errors_rejected(self) -> None:
        bad = dict(self.defaults)
        bad["Area"] = "0"
        bad["Eccentricity"] = "1.0"
        bad["Solidity"] = "1.05"
        bad["AspectRation"] = "0.9"
        bad["MajorAxisLength"] = "150"
        bad["MinorAxisLength"] = "200"

        ordered_df, errors, warnings = validate_inputs(bad, self.feature_stats)
        self.assertIsNone(ordered_df)
        self.assertEqual(warnings, [])
        self.assertEqual(len(errors), 5)

        # Separate check for ConvexArea < Area
        bad_convex = dict(self.defaults)
        bad_convex["Area"] = "50000"
        bad_convex["ConvexArea"] = "49000"
        df2, err2, _ = validate_inputs(bad_convex, self.feature_stats)
        self.assertIsNone(df2)
        self.assertTrue(any("ConvexArea" in msg for msg in err2))


if __name__ == "__main__":
    unittest.main()
