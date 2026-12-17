"""Milestone 4: Model Training, Cross-Validation, Evaluation, and Export.

Loads ``data/processed/dry_bean_processed.csv``, removes exact duplicate rows
with explicit logging to prevent train-test leakage, performs a stratified 80:20
split, trains and cross-validates five Scikit-learn classification pipelines,
evaluates test metrics, generates confusion matrix and feature importance plots,
and exports the best pipeline via Joblib.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.config import (
    BEST_MODEL_PATH,
    CV_FOLDS,
    EVALUATION_SUMMARY_PATH,
    FEATURE_COLUMNS,
    FIGURES_DIR,
    MODEL_METADATA_PATH,
    PROCESSED_CSV_PATH,
    PROCESSED_DATA_DIR,
    RANDOM_STATE,
    TARGET_COLUMN,
    TEST_SIZE,
)

DPI = 150
DEDUPLICATED_CSV_PATH = PROCESSED_DATA_DIR / "dry_bean_deduplicated.csv"


def load_and_deduplicate(
    input_path: Path = PROCESSED_CSV_PATH,
    dedup_output_path: Path = DEDUPLICATED_CSV_PATH,
) -> pd.DataFrame:
    """Load processed CSV and remove exact duplicate rows to avoid split leakage."""
    if not input_path.exists():
        raise FileNotFoundError(
            f"Processed dataset not found at: {input_path}. "
            "Run 'python -m src.data_preprocessing' first."
        )

    df = pd.read_csv(input_path)
    initial_rows = len(df)
    exact_duplicates = int(df.duplicated().sum())

    if exact_duplicates > 0:
        df_clean = df.drop_duplicates(keep="first").reset_index(drop=True)
        print(
            f"Removed {exact_duplicates} exact duplicate rows "
            f"({initial_rows:,} -> {len(df_clean):,} rows) so identical records "
            "cannot appear in both training and test splits."
        )
    else:
        df_clean = df.copy()
        print(f"No exact duplicate rows found ({initial_rows:,} rows retained).")

    dedup_output_path.parent.mkdir(parents=True, exist_ok=True)
    df_clean.to_csv(dedup_output_path, index=False)
    print(f"Saved deduplicated dataset to: {dedup_output_path}")
    return df_clean


def build_model_pipelines(random_state: int = RANDOM_STATE) -> dict[str, Pipeline]:
    """Create leakage-safe Scikit-learn pipelines for all 5 models."""
    return {
        "Logistic Regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    LogisticRegression(max_iter=2000, random_state=random_state),
                ),
            ]
        ),
        "K-Nearest Neighbors": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    KNeighborsClassifier(n_neighbors=7, weights="distance"),
                ),
            ]
        ),
        "Decision Tree": Pipeline(
            [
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
        "Random Forest": Pipeline(
            [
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
        "Gradient Boosting": Pipeline(
            [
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
    }


def evaluate_models(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    pipelines: dict[str, Pipeline],
) -> tuple[pd.DataFrame, dict[str, Pipeline], dict[str, np.ndarray]]:
    """Run stratified CV on training split, fit pipelines, and evaluate on test split."""
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    scoring = {
        "accuracy": "accuracy",
        "precision_macro": "precision_macro",
        "recall_macro": "recall_macro",
        "f1_macro": "f1_macro",
    }

    rows: list[dict] = []
    fitted_models: dict[str, Pipeline] = {}
    predictions: dict[str, np.ndarray] = {}

    for name, pipeline in pipelines.items():
        start_time = time.perf_counter()

        cv_results = cross_validate(
            clone(pipeline),
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            n_jobs=1,
        )

        fitted = clone(pipeline)
        fitted.fit(X_train, y_train)
        elapsed_sec = time.perf_counter() - start_time

        y_train_pred = fitted.predict(X_train)
        y_test_pred = fitted.predict(X_test)

        fitted_models[name] = fitted
        predictions[name] = y_test_pred

        rows.append(
            {
                "Model": name,
                "Train Accuracy": float(accuracy_score(y_train, y_train_pred)),
                "CV Accuracy Mean": float(np.mean(cv_results["test_accuracy"])),
                "CV Accuracy Std": float(np.std(cv_results["test_accuracy"])),
                "CV F1 Macro Mean": float(np.mean(cv_results["test_f1_macro"])),
                "CV F1 Macro Std": float(np.std(cv_results["test_f1_macro"])),
                "Test Accuracy": float(accuracy_score(y_test, y_test_pred)),
                "Test Precision (Macro)": float(
                    precision_score(y_test, y_test_pred, average="macro", zero_division=0)
                ),
                "Test Recall (Macro)": float(
                    recall_score(y_test, y_test_pred, average="macro", zero_division=0)
                ),
                "Test F1 (Macro)": float(
                    f1_score(y_test, y_test_pred, average="macro", zero_division=0)
                ),
                "Test Precision (Weighted)": float(
                    precision_score(y_test, y_test_pred, average="weighted", zero_division=0)
                ),
                "Test Recall (Weighted)": float(
                    recall_score(y_test, y_test_pred, average="weighted", zero_division=0)
                ),
                "Test F1 (Weighted)": float(
                    f1_score(y_test, y_test_pred, average="weighted", zero_division=0)
                ),
                "Fit+CV Time (s)": float(elapsed_sec),
            }
        )

    results_df = (
        pd.DataFrame(rows)
        .sort_values(by=["Test F1 (Macro)", "Test Accuracy"], ascending=False)
        .reset_index(drop=True)
    )
    return results_df, fitted_models, predictions


def plot_model_comparison(results_df: pd.DataFrame, output_path: Path) -> Path:
    """Plot CV Macro F1, Test Accuracy, and Test Macro F1 across all 5 models."""
    melted = results_df.melt(
        id_vars="Model",
        value_vars=["CV Accuracy Mean", "Test Accuracy", "CV F1 Macro Mean", "Test F1 (Macro)"],
        var_name="Metric",
        value_name="Score",
    )

    fig, ax = plt.subplots(figsize=(11, 5.5))
    sns.barplot(data=melted, x="Model", y="Score", hue="Metric", palette="Set2", ax=ax)
    ax.set_title("Model Performance Comparison (5-Fold CV vs. 20% Test Split)", fontsize=13, fontweight="bold")
    ax.set_xlabel("")
    ax.set_ylabel("Score", fontsize=11)
    min_score = max(0.0, float(melted["Score"].min()) - 0.05)
    ax.set_ylim(min_score, 1.01)
    ax.tick_params(axis="x", rotation=15)
    ax.legend(title="Metric", loc="lower right")

    fig.tight_layout()
    fig.savefig(output_path, dpi=DPI)
    plt.close(fig)
    return output_path


def plot_all_confusion_matrices(
    y_test: pd.Series,
    predictions: dict[str, np.ndarray],
    class_labels: list[str],
    model_order: list[str],
    output_path: Path,
) -> Path:
    """Generate a combined grid of confusion matrices for all trained models."""
    fig, axes = plt.subplots(2, 3, figsize=(18, 11))
    axes_flat = axes.flatten()

    for idx, model_name in enumerate(model_order):
        ax = axes_flat[idx]
        cm = confusion_matrix(y_test, predictions[model_name], labels=class_labels)
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=class_labels,
            yticklabels=class_labels,
            annot_kws={"size": 8},
            ax=ax,
        )
        acc = accuracy_score(y_test, predictions[model_name])
        f1_mac = f1_score(y_test, predictions[model_name], average="macro")
        ax.set_title(f"{model_name}\nAcc: {acc:.4f} | Macro F1: {f1_mac:.4f}", fontsize=11, fontweight="bold")
        ax.set_xlabel("Predicted Class", fontsize=9)
        ax.set_ylabel("Actual Class", fontsize=9)
        ax.tick_params(axis="x", rotation=35, labelsize=8)
        ax.tick_params(axis="y", rotation=0, labelsize=8)

    axes_flat[-1].axis("off")
    fig.suptitle("Confusion Matrices on Held-Out 20% Stratified Test Set", fontsize=15, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(output_path, dpi=DPI)
    plt.close(fig)
    return output_path


def plot_best_confusion_matrix(
    y_test: pd.Series,
    y_pred: np.ndarray,
    class_labels: list[str],
    best_model_name: str,
    output_path: Path,
) -> Path:
    """Generate a high-clarity normalized + count confusion matrix for the winning model."""
    cm = confusion_matrix(y_test, y_pred, labels=class_labels)
    cm_pct = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100.0
    annot_labels = np.array(
        [[f"{cm[i, j]}\n({cm_pct[i, j]:.1f}%)" for j in range(len(class_labels))] for i in range(len(class_labels))]
    )

    fig, ax = plt.subplots(figsize=(9.5, 7.5))
    sns.heatmap(
        cm_pct,
        annot=annot_labels,
        fmt="",
        cmap="Blues",
        xticklabels=class_labels,
        yticklabels=class_labels,
        cbar_kws={"label": "Row Recall (%)"},
        annot_kws={"size": 8.5},
        ax=ax,
    )
    ax.set_title(f"Best Model Confusion Matrix: {best_model_name} (Test Set)", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Predicted Variety", fontsize=11)
    ax.set_ylabel("Actual Variety", fontsize=11)
    ax.tick_params(axis="x", rotation=30)
    ax.tick_params(axis="y", rotation=0)

    fig.tight_layout()
    fig.savefig(output_path, dpi=DPI)
    plt.close(fig)
    return output_path


def compute_and_plot_feature_importance(
    best_model: Pipeline,
    best_model_name: str,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    output_path: Path,
) -> pd.DataFrame:
    """Compute test-set permutation importance (and native tree importance if available)."""
    perm = permutation_importance(
        best_model,
        X_test,
        y_test,
        scoring="f1_macro",
        n_repeats=10,
        random_state=RANDOM_STATE,
        n_jobs=1,
    )

    importance_df = pd.DataFrame(
        {
            "Feature": FEATURE_COLUMNS,
            "Permutation Importance (Macro F1 Drop)": perm.importances_mean,
            "Permutation Std": perm.importances_std,
        }
    )

    classifier = best_model.named_steps["classifier"]
    if hasattr(classifier, "feature_importances_"):
        importance_df["Native Impurity Importance"] = classifier.feature_importances_

    importance_df = importance_df.sort_values(
        by="Permutation Importance (Macro F1 Drop)", ascending=False
    ).reset_index(drop=True)

    has_native = "Native Impurity Importance" in importance_df.columns
    ncols = 2 if has_native else 1
    fig, axes = plt.subplots(1, ncols, figsize=(7.5 * ncols, 6.5))
    if ncols == 1:
        axes = [axes]

    sns.barplot(
        data=importance_df,
        y="Feature",
        x="Permutation Importance (Macro F1 Drop)",
        color="#2b6cb0",
        ax=axes[0],
    )
    axes[0].set_title(
        f"Test-Set Permutation Importance ({best_model_name})",
        fontsize=12,
        fontweight="bold",
    )
    axes[0].set_xlabel("Mean Macro F1 Drop When Shuffled", fontsize=10)
    axes[0].set_ylabel("Feature", fontsize=10)

    if has_native:
        native_sorted = importance_df.sort_values(by="Native Impurity Importance", ascending=False)
        sns.barplot(
            data=native_sorted,
            y="Feature",
            x="Native Impurity Importance",
            color="#2f855a",
            ax=axes[1],
        )
        axes[1].set_title(
            f"Tree-Based Impurity Importance ({best_model_name})",
            fontsize=12,
            fontweight="bold",
        )
        axes[1].set_xlabel("Normalized Gini/Impurity Importance", fontsize=10)
        axes[1].set_ylabel("")

    fig.tight_layout()
    fig.savefig(output_path, dpi=DPI)
    plt.close(fig)
    return importance_df


def build_feature_stats(X_train: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Compute lightweight training-set bounds and medians for Streamlit validation."""
    stats: dict[str, dict[str, float]] = {}
    for col in FEATURE_COLUMNS:
        series = X_train[col]
        stats[col] = {
            "min": float(series.min()),
            "max": float(series.max()),
            "median": float(series.median()),
            "q01": float(series.quantile(0.01)),
            "q99": float(series.quantile(0.99)),
        }
    return stats


def run_training_pipeline() -> dict:
    """Execute end-to-end training, evaluation, plotting, and Joblib export."""
    sns.set_theme(style="whitegrid", context="notebook")
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    BEST_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    df = load_and_deduplicate()
    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE,
    )
    print(f"Stratified 80:20 split -> Train: {len(X_train):,} rows | Test: {len(X_test):,} rows")

    pipelines = build_model_pipelines()
    results_df, fitted_models, predictions = evaluate_models(
        X_train, X_test, y_train, y_test, pipelines
    )

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 160)
    print("\n" + "=" * 85)
    print("MODEL COMPARISON SUMMARY (SORTED BY TEST MACRO F1, THEN TEST ACCURACY)")
    print("=" * 85)
    print(results_df.round(4).to_string(index=False))

    best_model_name = str(results_df.iloc[0]["Model"])
    best_model = fitted_models[best_model_name]
    best_preds = predictions[best_model_name]
    class_labels = sorted(y.unique().tolist())

    print("\n" + "=" * 85)
    print(f"DETAILED TEST CLASSIFICATION REPORT — BEST MODEL: {best_model_name}")
    print("=" * 85)
    print(classification_report(y_test, best_preds, digits=4))

    model_order = results_df["Model"].tolist()
    plot_model_comparison(results_df, FIGURES_DIR / "07_model_comparison.png")
    plot_all_confusion_matrices(
        y_test,
        predictions,
        class_labels,
        model_order,
        FIGURES_DIR / "08_all_confusion_matrices.png",
    )
    plot_best_confusion_matrix(
        y_test,
        best_preds,
        class_labels,
        best_model_name,
        FIGURES_DIR / "09_best_model_confusion_matrix.png",
    )
    importance_df = compute_and_plot_feature_importance(
        best_model,
        best_model_name,
        X_test,
        y_test,
        FIGURES_DIR / "10_feature_importance.png",
    )

    print("=" * 85)
    print(f"FEATURE IMPORTANCE RANKING ({best_model_name})")
    print("=" * 85)
    print(importance_df.round(5).to_string(index=False))

    joblib.dump(best_model, BEST_MODEL_PATH, compress=3)
    print(f"\nSaved best model pipeline to: {BEST_MODEL_PATH} ({BEST_MODEL_PATH.stat().st_size:,} bytes)")

    best_row = results_df.iloc[0].to_dict()
    metadata = {
        "best_model_name": best_model_name,
        "trained_on_rows": int(len(X_train)),
        "tested_on_rows": int(len(X_test)),
        "deduplicated_total_rows": int(len(df)),
        "feature_columns": FEATURE_COLUMNS,
        "class_labels": class_labels,
        "best_model_metrics": {k: (float(v) if isinstance(v, (int, float, np.floating)) else v) for k, v in best_row.items()},
        "feature_stats": build_feature_stats(X_train),
    }
    MODEL_METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    summary_payload = {
        "deduplicated_rows": int(len(df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "cv_folds": CV_FOLDS,
        "best_model_name": best_model_name,
        "models": results_df.to_dict(orient="records"),
        "feature_importance": importance_df.to_dict(orient="records"),
    }
    EVALUATION_SUMMARY_PATH.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    print(f"Saved model metadata to: {MODEL_METADATA_PATH}")
    print(f"Saved evaluation summary to: {EVALUATION_SUMMARY_PATH}")

    return summary_payload


def main() -> int:
    try:
        run_training_pipeline()
        return 0
    except (FileNotFoundError, KeyError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
