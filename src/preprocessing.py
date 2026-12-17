"""Milestone 4: Data Preprocessing & Leakage-Free Pipeline Preparation.

Loads the cleaned Dry Bean dataset, deduplicates exact duplicate rows,
separates the 16 ordered numerical features from the ``Class`` target, performs
a stratified 80:20 train-test split (random_state=42), builds model-appropriate
preprocessing pipelines (StandardScaler for Logistic Regression & KNN;
passthrough without scaling for tree-based models), verifies zero data leakage
and preserved feature order, and saves preprocessing metadata to
``models/preprocessing_info.json``.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import (
    FEATURE_COLUMNS,
    MODELS_DIR,
    PROCESSED_CSV_PATH,
    RANDOM_STATE,
    TARGET_COLUMN,
    TEST_SIZE,
)

PREPROCESSING_INFO_PATH = MODELS_DIR / "preprocessing_info.json"
SCALED_PREPROCESSOR_PATH = MODELS_DIR / "scaled_preprocessor.joblib"


def load_features_and_target(
    input_path: Path = PROCESSED_CSV_PATH,
    drop_exact_duplicates: bool = True,
) -> tuple[pd.DataFrame, pd.Series, dict[str, int]]:
    """Load processed data and separate ordered 16 features from Class target."""
    if not input_path.exists():
        raise FileNotFoundError(
            f"Processed dataset not found at: {input_path}. "
            "Run 'python -m src.data_preprocessing' first."
        )

    df = pd.read_csv(input_path)
    missing_cols = [c for c in FEATURE_COLUMNS + [TARGET_COLUMN] if c not in df.columns]
    if missing_cols:
        raise KeyError(f"Missing expected columns: {missing_cols}")

    raw_rows = len(df)
    duplicate_count = int(df.duplicated().sum())
    if drop_exact_duplicates and duplicate_count > 0:
        df = df.drop_duplicates(keep="first").reset_index(drop=True)

    # Preserve exact canonical feature order defined in src/config.py
    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].astype(str).copy()

    counts = {
        "raw_rows": raw_rows,
        "duplicates_removed": duplicate_count if drop_exact_duplicates else 0,
        "final_rows": len(df),
    }
    return X, y, counts


def split_dataset(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Perform reproducible stratified 80:20 train-test splitting."""
    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )


def build_scaled_preprocessor(feature_columns: list[str] = FEATURE_COLUMNS) -> ColumnTransformer:
    """Preprocessor with StandardScaler for scale-sensitive models (LogReg, KNN)."""
    transformer = ColumnTransformer(
        transformers=[
            ("scaler", StandardScaler(), list(feature_columns)),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    transformer.set_output(transform="pandas")
    return transformer


def build_tree_preprocessor(feature_columns: list[str] = FEATURE_COLUMNS) -> ColumnTransformer:
    """Passthrough preprocessor for tree-based models (DT, RF, Gradient Boosting)."""
    transformer = ColumnTransformer(
        transformers=[
            ("passthrough", "passthrough", list(feature_columns)),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    transformer.set_output(transform="pandas")
    return transformer


def build_preprocessing_pipelines() -> dict[str, Pipeline]:
    """Create named Scikit-learn preprocessing pipelines by model family."""
    return {
        "scaled_models (Logistic Regression, KNN)": Pipeline(
            [("preprocessor", build_scaled_preprocessor(FEATURE_COLUMNS))]
        ),
        "tree_models (Decision Tree, Random Forest, Gradient Boosting)": Pipeline(
            [("preprocessor", build_tree_preprocessor(FEATURE_COLUMNS))]
        ),
    }


def save_preprocessing_artifacts(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    row_counts: dict[str, int],
    scaled_pipeline: Pipeline,
    info_path: Path = PREPROCESSING_INFO_PATH,
    preprocessor_path: Path = SCALED_PREPROCESSOR_PATH,
) -> dict:
    """Save training-only preprocessing statistics and fitted scaler pipeline."""
    info_path.parent.mkdir(parents=True, exist_ok=True)

    scaler: StandardScaler = scaled_pipeline.named_steps["preprocessor"].named_transformers_["scaler"]
    scaler_params = {
        col: {
            "mean": float(mean_val),
            "std": float(scale_val),
        }
        for col, mean_val, scale_val in zip(FEATURE_COLUMNS, scaler.mean_, scaler.scale_)
    }

    feature_bounds = {
        col: {
            "min": float(X_train[col].min()),
            "max": float(X_train[col].max()),
            "median": float(X_train[col].median()),
        }
        for col in FEATURE_COLUMNS
    }

    train_dist = y_train.value_counts(normalize=True).mul(100).round(2).to_dict()
    test_dist = y_test.value_counts(normalize=True).mul(100).round(2).to_dict()

    payload = {
        "feature_columns": FEATURE_COLUMNS,
        "target_column": TARGET_COLUMN,
        "class_labels": sorted(y_train.unique().tolist()),
        "row_counts": row_counts,
        "split_config": {
            "test_size": TEST_SIZE,
            "random_state": RANDOM_STATE,
            "stratified": True,
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
        },
        "class_distribution_percent": {
            "train": train_dist,
            "test": test_dist,
        },
        "scaling_policy": {
            "scaled_with_StandardScaler": ["Logistic Regression", "K-Nearest Neighbors"],
            "unscaled_passthrough": ["Decision Tree", "Random Forest", "Gradient Boosting"],
        },
        "training_scaler_params": scaler_params,
        "training_feature_bounds": feature_bounds,
    }

    info_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    joblib.dump(scaled_pipeline, preprocessor_path, compress=3)
    return payload


def run_preprocessing_verification() -> dict:
    """Run preprocessing steps, verify invariants, and print diagnostics."""
    X, y, row_counts = load_features_and_target()
    X_train, X_test, y_train, y_test = split_dataset(X, y)

    pipelines = build_preprocessing_pipelines()
    scaled_pipe = pipelines["scaled_models (Logistic Regression, KNN)"]
    tree_pipe = pipelines["tree_models (Decision Tree, Random Forest, Gradient Boosting)"]

    # Fit ONLY on X_train to strictly prevent data leakage
    X_train_scaled = scaled_pipe.fit_transform(X_train)
    X_test_scaled = scaled_pipe.transform(X_test)

    X_train_tree = tree_pipe.fit_transform(X_train)
    X_test_tree = tree_pipe.transform(X_test)

    # Verify feature names and order are preserved identically
    assert list(X_train_scaled.columns) == FEATURE_COLUMNS, "Scaled train feature order mismatch!"
    assert list(X_test_scaled.columns) == FEATURE_COLUMNS, "Scaled test feature order mismatch!"
    assert list(X_train_tree.columns) == FEATURE_COLUMNS, "Tree train feature order mismatch!"
    assert list(X_test_tree.columns) == FEATURE_COLUMNS, "Tree test feature order mismatch!"
    assert np.allclose(X_train_tree.to_numpy(), X_train.to_numpy()), "Tree features were altered!"

    payload = save_preprocessing_artifacts(
        X_train, X_test, y_train, y_test, row_counts, scaled_pipe
    )

    print("=" * 75)
    print("1. FEATURE / TARGET SEPARATION & DEDUPLICATION")
    print("=" * 75)
    print(f"Raw rows: {row_counts['raw_rows']:,} | Exact duplicates removed: {row_counts['duplicates_removed']}")
    print(f"X shape: {X.shape} | y shape: {y.shape}")
    print(f"Ordered feature names preserved ({len(X.columns)}): {list(X.columns)}")

    print("\n" + "=" * 75)
    print("2. STRATIFIED 80:20 SPLIT (random_state=42, stratify=y)")
    print("=" * 75)
    print(f"X_train: {X_train.shape} | X_test: {X_test.shape}")
    split_check = pd.DataFrame(
        {
            "Train Count": y_train.value_counts(),
            "Train (%)": (y_train.value_counts(normalize=True) * 100).round(2),
            "Test Count": y_test.value_counts(),
            "Test (%)": (y_test.value_counts(normalize=True) * 100).round(2),
        }
    )
    print(split_check)

    print("\n" + "=" * 75)
    print("3. PIPELINE VERIFICATION (NO DATA LEAKAGE & PRESERVED FEATURE ORDER)")
    print("=" * 75)
    print(f"Scaled train feature order matches config: {list(X_train_scaled.columns) == FEATURE_COLUMNS}")
    print(f"Tree train unscaled (exact match to raw X_train): {bool(np.allclose(X_train_tree.to_numpy(), X_train.to_numpy()))}")
    print("Sample scaled X_train stats (mean ~ 0, std ~ 1; fitted on X_train ONLY):")
    print(
        pd.DataFrame(
            {
                "Train Scaled Mean": X_train_scaled.mean().round(4),
                "Train Scaled Std": X_train_scaled.std(ddof=0).round(4),
                "Test Scaled Mean": X_test_scaled.mean().round(4),
            }
        ).head(6)
    )

    print("\n" + "=" * 75)
    print("4. SAVED PREPROCESSING ARTIFACTS")
    print("=" * 75)
    print(f"Saved preprocessing metadata to: {PREPROCESSING_INFO_PATH}")
    print(f"Saved fitted scaled preprocessor to: {SCALED_PREPROCESSOR_PATH}")
    return payload


def main() -> int:
    try:
        run_preprocessing_verification()
        return 0
    except (FileNotFoundError, KeyError, AssertionError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
