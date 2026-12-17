"""Unit tests for raw dataset loading, schema verification, and EDA/eval artifacts."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import pandas as pd

from src.config import FEATURE_COLUMNS, FIGURES_DIR, TARGET_COLUMN
from src.data_loader import load_raw_dataset, verify_dataset
from src.data_preprocessing import save_processed_dataset


class TestDatasetLoadingAndArtifacts(unittest.TestCase):
    def test_load_and_verify_official_raw_dataset(self) -> None:
        df = load_raw_dataset()
        summary = verify_dataset(df)

        self.assertEqual(summary["rows"], 13611)
        self.assertEqual(summary["columns"], 17)
        self.assertEqual(summary["missing_expected_columns"], [])
        self.assertEqual(summary["extra_columns"], [])
        self.assertEqual(summary["total_missing_cells"], 0)
        self.assertEqual(summary["duplicate_rows"], 68)
        self.assertEqual(
            summary["unique_classes"],
            ["BARBUNYA", "BOMBAY", "CALI", "DERMASON", "HOROZ", "SEKER", "SIRA"],
        )

    def test_save_processed_dataset_preserves_rows_and_schema(self) -> None:
        df = load_raw_dataset()
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_csv = Path(tmp_dir) / "processed_test.csv"
            cleaned = save_processed_dataset(df, output_path=out_csv)
            self.assertTrue(out_csv.exists())
            reloaded = pd.read_csv(out_csv)
            self.assertEqual(reloaded.shape, (13611, 17))
            self.assertEqual(list(reloaded.columns), FEATURE_COLUMNS + [TARGET_COLUMN])
            self.assertEqual(len(cleaned), 13611)

    def test_eda_and_evaluation_visualizations_exist_and_non_empty(self) -> None:
        expected_figures = [
            "01_class_distribution.png",
            "02_feature_histograms.png",
            "03_important_features_boxplots.png",
            "04_correlation_heatmap.png",
            "05_selected_features_pairplot.png",
            "06_class_wise_feature_comparison.png",
            "eval_model_comparison.png",
            "eval_feature_importance.png",
            "eval_cm_gradient_boosting.png",
            "eval_cm_logistic_regression.png",
            "eval_cm_random_forest.png",
            "eval_cm_k_nearest_neighbors.png",
            "eval_cm_decision_tree.png",
        ]
        for filename in expected_figures:
            path = FIGURES_DIR / filename
            self.assertTrue(path.exists(), f"Missing figure: {path}")
            self.assertGreater(path.stat().st_size, 1000, f"Empty figure: {path}")


if __name__ == "__main__":
    unittest.main()
