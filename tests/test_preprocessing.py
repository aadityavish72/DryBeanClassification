"""Unit tests for dataset separation, stratified split, and leakage-free pipelines."""

from __future__ import annotations

import unittest

import numpy as np

from src.config import FEATURE_COLUMNS
from src.preprocessing import (
    build_preprocessing_pipelines,
    load_features_and_target,
    split_dataset,
)


class TestPreprocessingInvariants(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.X, cls.y, cls.counts = load_features_and_target()
        cls.X_train, cls.X_test, cls.y_train, cls.y_test = split_dataset(cls.X, cls.y)

    def test_deduplication_and_feature_order(self) -> None:
        self.assertEqual(self.counts["raw_rows"], 13611)
        self.assertEqual(self.counts["duplicates_removed"], 68)
        self.assertEqual(self.X.shape, (13543, 16))
        self.assertEqual(self.y.shape, (13543,))
        self.assertEqual(list(self.X.columns), FEATURE_COLUMNS)

    def test_stratified_80_20_split_is_reproducible(self) -> None:
        self.assertEqual(len(self.X_train), 10834)
        self.assertEqual(len(self.X_test), 2709)

        X_tr2, X_te2, y_tr2, y_te2 = split_dataset(self.X, self.y)
        self.assertTrue(self.X_train.index.equals(X_tr2.index))
        self.assertTrue(self.X_test.index.equals(X_te2.index))
        self.assertTrue(self.y_train.equals(y_tr2))
        self.assertTrue(self.y_test.equals(y_te2))

        train_share = self.y_train.value_counts(normalize=True)
        test_share = self.y_test.value_counts(normalize=True)
        for cls_name in train_share.index:
            self.assertAlmostEqual(
                float(train_share[cls_name]),
                float(test_share[cls_name]),
                delta=0.002,
            )

    def test_pipelines_prevent_leakage_and_preserve_columns(self) -> None:
        pipelines = build_preprocessing_pipelines()
        scaled_pipe = pipelines["scaled_models (Logistic Regression, KNN)"]
        tree_pipe = pipelines["tree_models (Decision Tree, Random Forest, Gradient Boosting)"]

        X_train_scaled = scaled_pipe.fit_transform(self.X_train)
        X_test_scaled = scaled_pipe.transform(self.X_test)

        self.assertEqual(list(X_train_scaled.columns), FEATURE_COLUMNS)
        self.assertEqual(list(X_test_scaled.columns), FEATURE_COLUMNS)
        self.assertTrue(np.allclose(X_train_scaled.mean().to_numpy(), 0.0, atol=1e-9))
        self.assertTrue(np.allclose(X_train_scaled.std(ddof=0).to_numpy(), 1.0, atol=1e-9))
        # Test split uses training statistics, so its mean is not forced to zero
        self.assertFalse(np.allclose(X_test_scaled.mean().to_numpy(), 0.0, atol=1e-4))

        X_train_tree = tree_pipe.fit_transform(self.X_train)
        X_test_tree = tree_pipe.transform(self.X_test)
        self.assertEqual(list(X_train_tree.columns), FEATURE_COLUMNS)
        self.assertEqual(list(X_test_tree.columns), FEATURE_COLUMNS)
        self.assertTrue(np.allclose(X_train_tree.to_numpy(), self.X_train.to_numpy()))
        self.assertTrue(np.allclose(X_test_tree.to_numpy(), self.X_test.to_numpy()))


if __name__ == "__main__":
    unittest.main()
