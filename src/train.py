"""Milestone 5: Model Training & 5-Fold Stratified Cross-Validation.

Reuses the stratified 80:20 split and model-appropriate preprocessing pipelines
from ``src.preprocessing`` to train five Scikit-learn classifiers strictly on
the training set, runs 5-fold stratified cross-validation on ``X_train``,
records exact CV accuracy scores, and saves each fitted pipeline under
``models/trained/``.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.config import CV_FOLDS, MODELS_DIR, RANDOM_STATE, REPORTS_DIR
from src.preprocessing import (
    build_scaled_preprocessor,
    build_tree_preprocessor,
    load_features_and_target,
    split_dataset,
)

TRAINED_MODELS_DIR = MODELS_DIR / "trained"
CV_SUMMARY_PATH = REPORTS_DIR / "cv_training_summary.json"


def build_classifier_pipelines(random_state: int = RANDOM_STATE) -> dict[str, tuple[str, Pipeline]]:
    """Build five Scikit-learn pipelines using Milestone 4 preprocessors."""
    return {
        "Logistic Regression": (
            "logistic_regression.joblib",
            Pipeline(
                [
                    ("preprocessor", build_scaled_preprocessor()),
                    (
                        "classifier",
                        LogisticRegression(max_iter=2000, random_state=random_state),
                    ),
                ]
            ),
        ),
        "K-Nearest Neighbors": (
            "k_nearest_neighbors.joblib",
            Pipeline(
                [
                    ("preprocessor", build_scaled_preprocessor()),
                    (
                        "classifier",
                        KNeighborsClassifier(n_neighbors=7, weights="distance"),
                    ),
                ]
            ),
        ),
        "Decision Tree": (
            "decision_tree.joblib",
            Pipeline(
                [
                    ("preprocessor", build_tree_preprocessor()),
                    (
                        "classifier",
                        DecisionTreeClassifier(
                            max_depth=12,
                            min_samples_leaf=5,
                            random_state=random_state,
                        ),
                    ),
                ]
            ),
        ),
        "Random Forest": (
            "random_forest.joblib",
            Pipeline(
                [
                    ("preprocessor", build_tree_preprocessor()),
                    (
                        "classifier",
                        RandomForestClassifier(
                            n_estimators=150,
                            min_samples_leaf=2,
                            n_jobs=2,
                            random_state=random_state,
                        ),
                    ),
                ]
            ),
        ),
        "Gradient Boosting": (
            "gradient_boosting.joblib",
            Pipeline(
                [
                    ("preprocessor", build_tree_preprocessor()),
                    (
                        "classifier",
                        GradientBoostingClassifier(
                            n_estimators=100,
                            learning_rate=0.1,
                            max_depth=3,
                            random_state=random_state,
                        ),
                    ),
                ]
            ),
        ),
    }


def train_and_cross_validate(
    trained_dir: Path = TRAINED_MODELS_DIR,
    summary_path: Path = CV_SUMMARY_PATH,
) -> list[dict]:
    """Train all five models on X_train, run 5-fold stratified CV, and save artifacts."""
    trained_dir.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)

    X, y, row_counts = load_features_and_target()
    X_train, X_test, y_train, y_test = split_dataset(X, y)

    print(
        f"Loaded deduplicated dataset: {row_counts['final_rows']:,} rows "
        f"(Train: {len(X_train):,} | Held-out Test untouched: {len(X_test):,})",
        flush=True,
    )

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    pipelines = build_classifier_pipelines()
    records: list[dict] = []

    for idx, (model_name, (filename, pipeline)) in enumerate(pipelines.items(), start=1):
        print(f"\n[{idx}/{len(pipelines)}] Training and cross-validating: {model_name}...", flush=True)
        t0 = time.perf_counter()

        # 5-fold stratified CV strictly on training split (never touching X_test/y_test)
        cv_scores = cross_val_score(
            clone(pipeline),
            X_train,
            y_train,
            cv=cv,
            scoring="accuracy",
            n_jobs=1,
        )

        # Fit final pipeline on the full 80% training split
        fitted_pipeline = clone(pipeline)
        fitted_pipeline.fit(X_train, y_train)
        elapsed_sec = time.perf_counter() - t0

        train_acc = float(accuracy_score(y_train, fitted_pipeline.predict(X_train)))
        artifact_path = trained_dir / filename
        joblib.dump(fitted_pipeline, artifact_path, compress=3)

        fold_scores = [round(float(s), 4) for s in cv_scores]
        cv_mean = float(np.mean(cv_scores))
        cv_std = float(np.std(cv_scores))

        print(f"    Fold accuracies : {fold_scores}", flush=True)
        print(f"    CV Accuracy     : {cv_mean:.4f} +/- {cv_std:.4f}", flush=True)
        print(f"    Train Accuracy  : {train_acc:.4f}", flush=True)
        print(f"    Elapsed Time    : {elapsed_sec:.2f} s", flush=True)
        print(f"    Saved Pipeline  : {artifact_path} ({artifact_path.stat().st_size:,} bytes)", flush=True)

        records.append(
            {
                "Model": model_name,
                "CV Fold Accuracies": [float(s) for s in cv_scores],
                "CV Accuracy Mean": cv_mean,
                "CV Accuracy Std": cv_std,
                "Train Accuracy": train_acc,
                "Elapsed Time (s)": float(elapsed_sec),
                "Artifact Path": str(artifact_path),
            }
        )

    results_df = (
        pd.DataFrame(records)
        .drop(columns=["CV Fold Accuracies"])
        .sort_values(by="CV Accuracy Mean", ascending=False)
        .reset_index(drop=True)
    )

    print("\n" + "=" * 80, flush=True)
    print("TRAINING & 5-FOLD STRATIFIED CV ACCURACY SUMMARY (TRAINING SET ONLY)")
    print("=" * 80, flush=True)
    print(results_df.round(4).to_string(index=False), flush=True)

    payload = {
        "train_rows": int(len(X_train)),
        "held_out_test_rows_untouched": int(len(X_test)),
        "cv_folds": CV_FOLDS,
        "random_state": RANDOM_STATE,
        "models": records,
    }
    summary_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved CV training summary to: {summary_path}", flush=True)
    return records


def main() -> int:
    try:
        train_and_cross_validate()
        return 0
    except (FileNotFoundError, KeyError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
