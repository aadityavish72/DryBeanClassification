"""Milestone 6: Model Evaluation on the Untouched 20% Test Split.

Loads the five trained pipelines saved by ``src/train.py``, evaluates them
on the held-out stratified test dataset (``X_test``, ``y_test``), computes
accuracy, macro precision/recall/F1, weighted F1, and per-class classification
reports, compares CV vs. test metrics to assess overfitting/underfitting,
exports individual confusion matrices, a comparison bar chart, a CSV report,
feature importance analyses (Random Forest + selected model), and saves the
selected model and feature metadata via Joblib.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import sys
import time

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import sklearn
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.config import (
    FEATURE_COLUMNS,
    FIGURES_DIR,
    MODELS_DIR,
    RANDOM_STATE,
    REPORTS_DIR,
    TARGET_COLUMN,
)
from src.preprocessing import load_features_and_target, split_dataset
from src.train import CV_SUMMARY_PATH, TRAINED_MODELS_DIR

DPI = 150
COMPARISON_CSV_PATH = REPORTS_DIR / "model_comparison_report.csv"
SELECTED_MODEL_PATH = MODELS_DIR / "selected_model.joblib"
SELECTED_METADATA_JOBLIB_PATH = MODELS_DIR / "selected_model_metadata.joblib"
SELECTED_METADATA_JSON_PATH = MODELS_DIR / "selected_model_metadata.json"

MODEL_ARTIFACTS = {
    "Logistic Regression": "logistic_regression.joblib",
    "K-Nearest Neighbors": "k_nearest_neighbors.joblib",
    "Decision Tree": "decision_tree.joblib",
    "Random Forest": "random_forest.joblib",
    "Gradient Boosting": "gradient_boosting.joblib",
}


def load_cv_summary(path: Path = CV_SUMMARY_PATH) -> dict[str, dict]:
    """Load 5-fold CV accuracy records saved during Milestone 5."""
    if not path.exists():
        raise FileNotFoundError(
            f"CV summary not found at: {path}. Run 'python -m src.train' first."
        )
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {item["Model"]: item for item in payload["models"]}


def load_trained_pipelines(trained_dir: Path = TRAINED_MODELS_DIR) -> dict[str, tuple[object, int]]:
    """Load all five saved Scikit-learn pipelines and their file sizes in bytes."""
    loaded: dict[str, tuple[object, int]] = {}
    for model_name, filename in MODEL_ARTIFACTS.items():
        path = trained_dir / filename
        if not path.exists():
            raise FileNotFoundError(
                f"Trained pipeline missing for '{model_name}' at: {path}. "
                "Run 'python -m src.train' first."
            )
        loaded[model_name] = (joblib.load(path), path.stat().st_size)
    return loaded


def slugify(name: str) -> str:
    return name.lower().replace(" ", "_").replace("-", "_")


def plot_single_confusion_matrix(
    y_test: pd.Series,
    y_pred: np.ndarray,
    class_labels: list[str],
    model_name: str,
    test_acc: float,
    macro_f1: float,
    output_path: Path,
) -> Path:
    """Save a crisp individual confusion matrix with raw counts and row recall %."""
    cm = confusion_matrix(y_test, y_pred, labels=class_labels)
    cm_pct = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100.0
    annot = np.array(
        [
            [f"{cm[i, j]}\n({cm_pct[i, j]:.1f}%)" for j in range(len(class_labels))]
            for i in range(len(class_labels))
        ]
    )

    fig, ax = plt.subplots(figsize=(8.8, 7.0))
    sns.heatmap(
        cm_pct,
        annot=annot,
        fmt="",
        cmap="Blues",
        xticklabels=class_labels,
        yticklabels=class_labels,
        cbar_kws={"label": "Row Recall (%)"},
        annot_kws={"size": 8.5},
        ax=ax,
    )
    ax.set_title(
        f"Confusion Matrix — {model_name}\nTest Accuracy: {test_acc:.4f} | Macro F1: {macro_f1:.4f}",
        fontsize=12.5,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Predicted Bean Variety", fontsize=10.5)
    ax.set_ylabel("Actual Bean Variety", fontsize=10.5)
    ax.tick_params(axis="x", rotation=30, labelsize=9)
    ax.tick_params(axis="y", rotation=0, labelsize=9)

    fig.tight_layout()
    fig.savefig(output_path, dpi=DPI)
    plt.close(fig)
    return output_path


def plot_evaluation_comparison(results_df: pd.DataFrame, output_path: Path) -> Path:
    """Save a grouped bar chart comparing CV Accuracy and Test Metrics across models."""
    melted = results_df.melt(
        id_vars="Model",
        value_vars=[
            "CV Accuracy Mean",
            "Test Accuracy",
            "Test Macro F1",
            "Test Weighted F1",
        ],
        var_name="Metric",
        value_name="Score",
    )

    fig, ax = plt.subplots(figsize=(11, 6.0))
    sns.barplot(data=melted, x="Model", y="Score", hue="Metric", palette="Set2", ax=ax)
    ax.set_title(
        "Model Evaluation Comparison (5-Fold CV Accuracy vs. Untouched Test Metrics)",
        fontsize=13,
        fontweight="bold",
        pad=14,
    )
    ax.set_xlabel("")
    ax.set_ylabel("Score", fontsize=11)
    min_score = max(0.0, float(melted["Score"].min()) - 0.04)
    ax.set_ylim(min_score, 0.98)
    ax.tick_params(axis="x", rotation=12)
    ax.legend(
        title="Metric",
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
        ncol=4,
        frameon=True,
    )

    fig.tight_layout()
    fig.savefig(output_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return output_path


def extract_feature_importance(
    pipeline: object,
    model_name: str,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> pd.DataFrame:
    """Return native feature importances (where supported) and test permutation importance."""
    perm = permutation_importance(
        pipeline,
        X_test,
        y_test,
        scoring="f1_macro",
        n_repeats=10,
        random_state=RANDOM_STATE,
        n_jobs=1,
    )
    df = pd.DataFrame(
        {
            "Feature": FEATURE_COLUMNS,
            "Permutation Importance (Macro F1 Drop)": perm.importances_mean,
            "Permutation Std": perm.importances_std,
        }
    )

    clf = pipeline.named_steps["classifier"]
    if hasattr(clf, "feature_importances_"):
        df["Native Feature Importance"] = clf.feature_importances_
    elif hasattr(clf, "coef_"):
        df["Mean Abs Coefficient"] = np.mean(np.abs(clf.coef_), axis=0)

    sort_col = (
        "Native Feature Importance"
        if "Native Feature Importance" in df.columns
        else "Permutation Importance (Macro F1 Drop)"
    )
    return df.sort_values(by=sort_col, ascending=False).reset_index(drop=True)


def plot_rf_and_best_importance(
    rf_imp: pd.DataFrame,
    best_imp: pd.DataFrame,
    best_model_name: str,
    output_path: Path,
) -> Path:
    """Plot Random Forest native feature importance alongside the selected model."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.5))

    sns.barplot(
        data=rf_imp,
        y="Feature",
        x="Native Feature Importance",
        color="#2f855a",
        ax=axes[0],
    )
    axes[0].set_title("Random Forest — Native Impurity Importance", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Normalized Importance", fontsize=10)
    axes[0].set_ylabel("Feature", fontsize=10)

    if "Native Feature Importance" in best_imp.columns:
        best_col = "Native Feature Importance"
        best_xlabel = "Normalized Importance"
        best_title = f"{best_model_name} (Selected) — Native Importance"
    else:
        best_col = "Permutation Importance (Macro F1 Drop)"
        best_xlabel = "Macro F1 Drop When Shuffled"
        best_title = f"{best_model_name} (Selected) — Permutation Importance"

    best_sorted = best_imp.sort_values(by=best_col, ascending=False)
    sns.barplot(
        data=best_sorted,
        y="Feature",
        x=best_col,
        color="#2b6cb0",
        ax=axes[1],
    )
    axes[1].set_title(best_title, fontsize=12, fontweight="bold")
    axes[1].set_xlabel(best_xlabel, fontsize=10)
    axes[1].set_ylabel("")

    fig.suptitle("Feature Importance Analysis (Random Forest vs. Selected Model)", fontsize=14, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(output_path, dpi=DPI)
    plt.close(fig)
    return output_path


def select_final_model(results_df: pd.DataFrame) -> tuple[str, str]:
    """Select the final model strictly using training-set CV and practical footprint.

    To avoid selecting on the untouched test split, candidates are filtered to
    lightweight artifacts (< 5 MB) and ranked by 5-fold training CV Accuracy
    (tie-broken by lower CV standard deviation), then reported with their
    held-out test metrics.
    """
    candidates = results_df[results_df["Model Size (KB)"] < 5120]
    if candidates.empty:
        candidates = results_df

    ranked = candidates.sort_values(
        by=["CV Accuracy Mean", "CV Accuracy Std"],
        ascending=[False, True],
    ).reset_index(drop=True)
    best = ranked.iloc[0]
    selected_name = str(best["Model"])
    rationale = (
        f"Selected '{selected_name}' strictly via training-set 5-Fold CV Accuracy "
        f"({best['CV Accuracy Mean']:.4f} +/- {best['CV Accuracy Std']:.4f}) within a "
        f"lightweight {best['Model Size (KB)']:.1f} KB deployment footprint; on the "
        f"untouched test set it achieved Accuracy = {best['Test Accuracy']:.4f}, "
        f"Macro F1 = {best['Test Macro F1']:.4f}, Weighted F1 = {best['Test Weighted F1']:.4f} "
        f"(Train-Test gap = {best['Overfitting Gap (Train - Test)']:.4f})."
    )
    return selected_name, rationale


def run_evaluation() -> dict:
    """Evaluate all 5 saved models on the held-out test set and export artifacts."""
    sns.set_theme(style="whitegrid", context="notebook")
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    X, y, _ = load_features_and_target()
    X_train, X_test, y_train, y_test = split_dataset(X, y)
    class_labels = sorted(y.unique().tolist())

    cv_summary = load_cv_summary()
    trained_pipelines = load_trained_pipelines()

    rows: list[dict] = []
    predictions: dict[str, np.ndarray] = {}
    reports_by_model: dict[str, str] = {}
    cm_paths: dict[str, Path] = {}

    for model_name, (pipeline, size_bytes) in trained_pipelines.items():
        t0 = time.perf_counter()
        y_pred = pipeline.predict(X_test)
        infer_ms = (time.perf_counter() - t0) * 1000.0

        predictions[model_name] = y_pred
        acc = float(accuracy_score(y_test, y_pred))
        macro_p = float(precision_score(y_test, y_pred, average="macro", zero_division=0))
        macro_r = float(recall_score(y_test, y_pred, average="macro", zero_division=0))
        macro_f1 = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
        weighted_f1 = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))

        cv_rec = cv_summary[model_name]
        train_acc = float(cv_rec["Train Accuracy"])
        cv_mean = float(cv_rec["CV Accuracy Mean"])
        cv_std = float(cv_rec["CV Accuracy Std"])

        rows.append(
            {
                "Model": model_name,
                "Train Accuracy": train_acc,
                "CV Accuracy Mean": cv_mean,
                "CV Accuracy Std": cv_std,
                "Test Accuracy": acc,
                "Test Macro Precision": macro_p,
                "Test Macro Recall": macro_r,
                "Test Macro F1": macro_f1,
                "Test Weighted F1": weighted_f1,
                "Overfitting Gap (Train - Test)": train_acc - acc,
                "CV - Test Diff": cv_mean - acc,
                "Test Inference (ms)": infer_ms,
                "Model Size (KB)": size_bytes / 1024.0,
            }
        )

        reports_by_model[model_name] = classification_report(
            y_test, y_pred, labels=class_labels, digits=4
        )
        cm_path = FIGURES_DIR / f"eval_cm_{slugify(model_name)}.png"
        plot_single_confusion_matrix(
            y_test, y_pred, class_labels, model_name, acc, macro_f1, cm_path
        )
        cm_paths[model_name] = cm_path

    results_df = (
        pd.DataFrame(rows)
        .sort_values(by=["Test Macro F1", "Test Accuracy"], ascending=False)
        .reset_index(drop=True)
    )
    results_df.to_csv(COMPARISON_CSV_PATH, index=False)

    comparison_chart_path = plot_evaluation_comparison(
        results_df, FIGURES_DIR / "eval_model_comparison.png"
    )

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 180)
    print("=" * 95)
    print(f"TEST EVALUATION SUMMARY (UNTOUCHED 20% TEST SPLIT: {len(X_test):,} SAMPLES)")
    print("=" * 95)
    print(results_df.round(4).to_string(index=False))

    print("\n" + "=" * 95)
    print("PER-CLASS CLASSIFICATION REPORTS (ALL 5 MODELS ON TEST SET)")
    print("=" * 95)
    for model_name in results_df["Model"]:
        print(f"\n--- {model_name} ---")
        print(reports_by_model[model_name])

    selected_name, selection_rationale = select_final_model(results_df)
    selected_pipeline, _ = trained_pipelines[selected_name]
    rf_pipeline, _ = trained_pipelines["Random Forest"]

    rf_imp = extract_feature_importance(rf_pipeline, "Random Forest", X_test, y_test)
    best_imp = (
        rf_imp
        if selected_name == "Random Forest"
        else extract_feature_importance(selected_pipeline, selected_name, X_test, y_test)
    )
    imp_chart_path = plot_rf_and_best_importance(
        rf_imp, best_imp, selected_name, FIGURES_DIR / "eval_feature_importance.png"
    )

    print("=" * 95)
    print("FEATURE IMPORTANCE — RANDOM FOREST")
    print("=" * 95)
    print(rf_imp.round(5).to_string(index=False))

    if selected_name != "Random Forest":
        print("\n" + "=" * 95)
        print(f"FEATURE IMPORTANCE — SELECTED MODEL ({selected_name})")
        print("=" * 95)
        print(best_imp.round(5).to_string(index=False))

    # Save selected model and feature metadata using Joblib (+ JSON copy for easy reading)
    joblib.dump(selected_pipeline, SELECTED_MODEL_PATH, compress=3)

    feature_bounds = {
        col: {
            "min": float(X_train[col].min()),
            "max": float(X_train[col].max()),
            "median": float(X_train[col].median()),
            "q01": float(X_train[col].quantile(0.01)),
            "q99": float(X_train[col].quantile(0.99)),
        }
        for col in FEATURE_COLUMNS
    }
    selected_row = results_df[results_df["Model"] == selected_name].iloc[0].to_dict()
    pipeline_steps = list(getattr(selected_pipeline, "named_steps", {}).keys())
    model_classes = [str(c) for c in getattr(selected_pipeline, "classes_", class_labels)]
    model_features = [str(f) for f in getattr(selected_pipeline, "feature_names_in_", FEATURE_COLUMNS)]
    metadata = {
        "model_version": "1.0.0",
        "saved_at_utc": datetime.now(timezone.utc).isoformat(),
        "selected_model_name": selected_name,
        "selection_rationale": selection_rationale,
        "pipeline_steps": pipeline_steps,
        "supports_predict_proba": bool(hasattr(selected_pipeline, "predict_proba")),
        "feature_columns": model_features,
        "target_column": TARGET_COLUMN,
        "class_labels": model_classes,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "environment": {
            "python_version": platform.python_version(),
            "scikit_learn_version": sklearn.__version__,
            "joblib_version": joblib.__version__,
            "pandas_version": pd.__version__,
            "numpy_version": np.__version__,
        },
        "metrics": {
            k: (float(v) if isinstance(v, (int, float, np.floating)) else v)
            for k, v in selected_row.items()
        },
        "feature_bounds": feature_bounds,
    }
    joblib.dump(metadata, SELECTED_METADATA_JOBLIB_PATH, compress=3)
    SELECTED_METADATA_JSON_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("\n" + "=" * 95)
    print("FINAL MODEL SELECTION & SAVED ARTIFACTS")
    print("=" * 95)
    print(selection_rationale)
    print(f"Saved CSV report             : {COMPARISON_CSV_PATH}")
    print(f"Saved comparison chart       : {comparison_chart_path}")
    print(f"Saved feature importance plot: {imp_chart_path}")
    for model_name, path in cm_paths.items():
        print(f"Saved CM ({model_name:<19}): {path}")
    print(f"Saved selected model (Joblib): {SELECTED_MODEL_PATH} ({SELECTED_MODEL_PATH.stat().st_size:,} bytes)")
    print(f"Saved metadata (Joblib)      : {SELECTED_METADATA_JOBLIB_PATH} ({SELECTED_METADATA_JOBLIB_PATH.stat().st_size:,} bytes)")

    return metadata


def main() -> int:
    try:
        run_evaluation()
        return 0
    except (FileNotFoundError, KeyError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
