"""Standalone Verification Script for Saved Model & Metadata Artifacts.

Loads ``models/selected_model.joblib`` and ``models/selected_model_metadata.joblib``
without retraining, verifies the complete preprocessing + classification pipeline,
feature names/order, all seven target classes, probability support, and version/
evaluation metadata, and compares predictions against the original fitted pipeline
in ``models/trained/`` on the held-out test split.
"""

from __future__ import annotations

from pathlib import Path
import sys

import joblib
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    FEATURE_COLUMNS,
    SELECTED_METADATA_JOBLIB_PATH,
    SELECTED_MODEL_PATH,
)
from src.evaluate import MODEL_ARTIFACTS
from src.predict import load_metadata, load_model, predict_bean_variety
from src.preprocessing import load_features_and_target, split_dataset
from src.train import TRAINED_MODELS_DIR


def verify_saved_model() -> dict:
    """Load saved artifacts, validate invariants, and compare predictions."""
    loaded_model = load_model(SELECTED_MODEL_PATH)
    metadata = load_metadata(SELECTED_METADATA_JOBLIB_PATH)

    selected_name = metadata["selected_model_name"]
    original_path = TRAINED_MODELS_DIR / MODEL_ARTIFACTS[selected_name]
    original_pipeline = joblib.load(original_path)

    # 1. Pipeline & schema checks
    loaded_steps = list(getattr(loaded_model, "named_steps", {}).keys())
    assert loaded_steps == ["preprocessor", "classifier"], (
        f"Expected ['preprocessor', 'classifier'], got {loaded_steps}"
    )
    assert list(loaded_model.feature_names_in_) == FEATURE_COLUMNS
    assert metadata["feature_columns"] == FEATURE_COLUMNS
    assert len(loaded_model.classes_) == 7
    assert [str(c) for c in loaded_model.classes_] == metadata["class_labels"]
    assert "model_version" in metadata and "environment" in metadata and "metrics" in metadata

    # 2. Load untouched test split and compare loaded vs. original fitted pipeline
    X, y, _ = load_features_and_target()
    _, X_test, _, y_test = split_dataset(X, y)

    loaded_preds = loaded_model.predict(X_test)
    orig_preds = original_pipeline.predict(X_test)
    exact_match_count = int(np.sum(loaded_preds == orig_preds))
    assert exact_match_count == len(X_test), (
        f"Prediction mismatch: {exact_match_count}/{len(X_test)} matched."
    )

    max_prob_diff = 0.0
    if hasattr(loaded_model, "predict_proba") and hasattr(original_pipeline, "predict_proba"):
        loaded_probs = loaded_model.predict_proba(X_test)
        orig_probs = original_pipeline.predict_proba(X_test)
        max_prob_diff = float(np.max(np.abs(loaded_probs - orig_probs)))
        assert np.allclose(loaded_probs, orig_probs, atol=1e-12), (
            f"Probability mismatch: max abs diff = {max_prob_diff}"
        )

    print("=" * 78)
    print("SAVED MODEL & METADATA VERIFICATION REPORT (NO RETRAINING)")
    print("=" * 78)
    print(f"Selected Model     : {selected_name} (v{metadata['model_version']})")
    print(f"Saved At (UTC)     : {metadata['saved_at_utc']}")
    print(f"Saved Pipeline Path: {SELECTED_MODEL_PATH}")
    print(f"Pipeline Steps     : {loaded_steps}")
    print(f"Feature Order Match: {list(loaded_model.feature_names_in_) == FEATURE_COLUMNS} (16 features)")
    print(f"Class Labels (7)   : {[str(c) for c in loaded_model.classes_]}")
    print(f"Supports Proba     : {hasattr(loaded_model, 'predict_proba')}")
    print(f"Environment        : {metadata['environment']}")
    print(
        f"Recorded Metrics   : Test Acc={metadata['metrics']['Test Accuracy']:.4f}, "
        f"Macro F1={metadata['metrics']['Test Macro F1']:.4f}, "
        f"CV Acc={metadata['metrics']['CV Accuracy Mean']:.4f}"
    )
    print(f"Parity vs Original : {exact_match_count}/{len(X_test)} predictions identical (max prob diff={max_prob_diff:.2e})")

    print("\nSample predictions across all 7 varieties (held-out test rows):")
    for cls_name in metadata["class_labels"]:
        idx = y_test[y_test == cls_name].index[0]
        row_df = X_test.loc[[idx], FEATURE_COLUMNS]
        res = predict_bean_variety(loaded_model, row_df)
        conf_str = f"{res['confidence']:.4f}" if res["confidence"] is not None else "N/A"
        print(f"  Actual={cls_name:<9} -> Predicted={res['predicted_class']:<9} (Confidence={conf_str})")

    return {
        "selected_name": selected_name,
        "exact_match_count": exact_match_count,
        "total_test_rows": len(X_test),
        "max_prob_diff": max_prob_diff,
    }


def main() -> int:
    try:
        verify_saved_model()
        return 0
    except (AssertionError, FileNotFoundError, KeyError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
