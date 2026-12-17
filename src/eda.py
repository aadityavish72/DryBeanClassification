"""Milestone 3: Exploratory Data Analysis (EDA) for Dry Bean Classification.

Reads the cleaned CSV from ``data/processed/dry_bean_processed.csv``, computes
exact descriptive and correlation statistics, and saves six readable,
lightweight visualizations under ``reports/figures/``.
"""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")  # Non-interactive backend keeps memory low on Windows.
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import (
    FEATURE_COLUMNS,
    FIGURES_DIR,
    PROCESSED_CSV_PATH,
    RANDOM_STATE,
    TARGET_COLUMN,
)

DPI = 150
IMPORTANT_FEATURES = [
    "Area",
    "Perimeter",
    "MajorAxisLength",
    "AspectRation",
    "roundness",
    "Compactness",
    "ShapeFactor1",
    "ShapeFactor3",
]
PAIRPLOT_FEATURES = [
    "Area",
    "AspectRation",
    "Solidity",
    "roundness",
    "ShapeFactor1",
]
CLASS_COMPARISON_FEATURES = [
    "Area",
    "AspectRation",
    "Compactness",
    "ShapeFactor1",
]


def configure_plot_style() -> None:
    """Apply a clean, consistent Seaborn/Matplotlib aesthetic."""
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams["figure.facecolor"] = "white"
    plt.rcParams["axes.facecolor"] = "white"


def load_processed_dataset(path: Path = PROCESSED_CSV_PATH) -> pd.DataFrame:
    """Load the cleaned CSV dataset and validate required columns."""
    if not path.exists():
        raise FileNotFoundError(
            f"Processed dataset not found at: {path}. "
            "Run 'python -m src.data_preprocessing' first."
        )
    df = pd.read_csv(path)
    missing = [c for c in FEATURE_COLUMNS + [TARGET_COLUMN] if c not in df.columns]
    if missing:
        raise KeyError(f"Missing expected columns in processed dataset: {missing}")
    return df


def print_eda_summaries(df: pd.DataFrame) -> None:
    """Print exact summary statistics, class-wise medians, and high correlations."""
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 140)

    print("=" * 75)
    print("SUMMARY STATISTICS (ALL 16 NUMERICAL FEATURES)")
    print("=" * 75)
    stats = df[FEATURE_COLUMNS].describe().T[["count", "mean", "std", "min", "50%", "max"]]
    print(stats.round(4))

    print("\n" + "=" * 75)
    print("CLASS-WISE MEDIAN VALUES (SELECTED FEATURES)")
    print("=" * 75)
    class_medians = (
        df.groupby(TARGET_COLUMN)[IMPORTANT_FEATURES]
        .median()
        .sort_values(by="Area", ascending=False)
    )
    print(class_medians.round(4))

    print("\n" + "=" * 75)
    print("STRONG FEATURE CORRELATIONS (|Pearson r| >= 0.85)")
    print("=" * 75)
    corr = df[FEATURE_COLUMNS].corr(numeric_only=True)
    strong_pairs = []
    cols = corr.columns
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            r_val = float(corr.iloc[i, j])
            if abs(r_val) >= 0.85:
                strong_pairs.append((cols[i], cols[j], r_val))
    strong_pairs.sort(key=lambda item: abs(item[2]), reverse=True)
    for f1, f2, r_val in strong_pairs:
        print(f"  {f1:<18} <-> {f2:<18} : r = {r_val:+.4f}")


def plot_class_distribution(df: pd.DataFrame, output_path: Path) -> Path:
    """1. Bar chart of dry bean variety counts and percentages."""
    counts = df[TARGET_COLUMN].value_counts()
    total = len(df)

    fig, ax = plt.subplots(figsize=(9, 5))
    palette = sns.color_palette("Set2", n_colors=len(counts))
    bars = ax.bar(counts.index, counts.values, color=palette, edgecolor="black", linewidth=0.6)

    for bar, count in zip(bars, counts.values):
        pct = (count / total) * 100
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + total * 0.005,
            f"{count:,}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    ax.set_title("Dry Bean Variety Distribution (n = 13,611)", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Bean Variety (Class)", fontsize=11)
    ax.set_ylabel("Number of Beans", fontsize=11)
    ax.set_ylim(0, counts.max() * 1.16)
    ax.grid(axis="x", visible=False)

    fig.tight_layout()
    fig.savefig(output_path, dpi=DPI)
    plt.close(fig)
    return output_path


def plot_feature_histograms(df: pd.DataFrame, output_path: Path) -> Path:
    """2. 4x4 grid of histograms for all 16 numerical features."""
    fig, axes = plt.subplots(4, 4, figsize=(16, 13))
    axes_flat = axes.flatten()

    for idx, feature in enumerate(FEATURE_COLUMNS):
        ax = axes_flat[idx]
        sns.histplot(df[feature], bins=35, kde=True, ax=ax, color="#2b6cb0", edgecolor="white")
        ax.set_title(feature, fontsize=11, fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylabel("Count", fontsize=9)
        ax.tick_params(labelsize=8)

    fig.suptitle(
        "Distributions of All 16 Numerical Physical Features",
        fontsize=15,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    fig.savefig(output_path, dpi=DPI)
    plt.close(fig)
    return output_path


def plot_important_boxplots(df: pd.DataFrame, output_path: Path) -> Path:
    """3. Box plots by bean variety for 8 key size and shape features."""
    class_order = (
        df.groupby(TARGET_COLUMN)["Area"].median().sort_values(ascending=False).index.tolist()
    )
    fig, axes = plt.subplots(2, 4, figsize=(18, 9))
    axes_flat = axes.flatten()

    for idx, feature in enumerate(IMPORTANT_FEATURES):
        ax = axes_flat[idx]
        sns.boxplot(
            data=df,
            x=TARGET_COLUMN,
            y=feature,
            order=class_order,
            hue=TARGET_COLUMN,
            hue_order=class_order,
            palette="Set2",
            legend=False,
            fliersize=2,
            linewidth=0.9,
            ax=ax,
        )
        ax.set_title(f"{feature} by Variety", fontsize=11, fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylabel(feature, fontsize=9)
        ax.tick_params(axis="x", rotation=35, labelsize=8)
        ax.tick_params(axis="y", labelsize=8)

    fig.suptitle(
        "Box Plots of Key Numerical Features Across Bean Varieties (Ordered by Median Area)",
        fontsize=14,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(output_path, dpi=DPI)
    plt.close(fig)
    return output_path


def plot_correlation_heatmap(df: pd.DataFrame, output_path: Path) -> Path:
    """4. Annotated Pearson correlation matrix for all 16 numerical features."""
    corr = df[FEATURE_COLUMNS].corr(numeric_only=True)

    fig, ax = plt.subplots(figsize=(13, 10))
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        vmin=-1.0,
        vmax=1.0,
        center=0.0,
        square=True,
        linewidths=0.4,
        annot_kws={"size": 7},
        cbar_kws={"shrink": 0.8, "label": "Pearson Correlation (r)"},
        ax=ax,
    )
    ax.set_title(
        "Pearson Correlation Heatmap of the 16 Physical Features",
        fontsize=14,
        fontweight="bold",
        pad=14,
    )
    ax.tick_params(axis="x", rotation=45, labelsize=9)
    ax.tick_params(axis="y", rotation=0, labelsize=9)

    fig.tight_layout()
    fig.savefig(output_path, dpi=DPI)
    plt.close(fig)
    return output_path


def plot_selected_pairplot(df: pd.DataFrame, output_path: Path) -> Path:
    """5. Pair plot on 5 low-redundancy features using a balanced stratified sample."""
    sampled_df = (
        df.groupby(TARGET_COLUMN, group_keys=False)[PAIRPLOT_FEATURES + [TARGET_COLUMN]]
        .apply(
            lambda group: group.sample(n=min(len(group), 250), random_state=RANDOM_STATE)
        )
        .reset_index(drop=True)
    )

    pair_grid = sns.pairplot(
        sampled_df,
        vars=PAIRPLOT_FEATURES,
        hue=TARGET_COLUMN,
        palette="Set2",
        diag_kind="kde",
        corner=True,
        height=2.3,
        plot_kws={"alpha": 0.55, "s": 14, "edgecolor": "none"},
    )
    pair_grid.fig.suptitle(
        f"Pair Plot of Selected Physical Features (Stratified Sample, n = {len(sampled_df):,})",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    pair_grid.savefig(output_path, dpi=DPI, bbox_inches="tight")
    plt.close(pair_grid.fig)
    return output_path


def plot_class_wise_comparisons(df: pd.DataFrame, output_path: Path) -> Path:
    """6. Class-wise violin + median comparisons for 4 complementary bean traits."""
    class_order = (
        df.groupby(TARGET_COLUMN)["Area"].median().sort_values(ascending=False).index.tolist()
    )
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    axes_flat = axes.flatten()

    titles = {
        "Area": "Bean Size: Area Distribution by Variety",
        "AspectRation": "Elongation: Aspect Ratio by Variety",
        "Compactness": "Compactness Distribution by Variety",
        "ShapeFactor1": "ShapeFactor1 Distribution by Variety",
    }

    for idx, feature in enumerate(CLASS_COMPARISON_FEATURES):
        ax = axes_flat[idx]
        sns.violinplot(
            data=df,
            x=TARGET_COLUMN,
            y=feature,
            order=class_order,
            hue=TARGET_COLUMN,
            hue_order=class_order,
            palette="Set2",
            legend=False,
            inner="quartile",
            cut=0,
            linewidth=0.9,
            ax=ax,
        )
        ax.set_title(titles[feature], fontsize=12, fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylabel(feature, fontsize=10)
        ax.tick_params(axis="x", rotation=30, labelsize=9)

    fig.suptitle(
        "Class-Wise Feature Comparisons Across the 7 Dry Bean Varieties",
        fontsize=14,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(output_path, dpi=DPI)
    plt.close(fig)
    return output_path


def run_eda(
    input_path: Path = PROCESSED_CSV_PATH,
    figures_dir: Path = FIGURES_DIR,
) -> list[Path]:
    """Run full EDA pipeline: print summaries and export all figures."""
    configure_plot_style()
    figures_dir.mkdir(parents=True, exist_ok=True)
    df = load_processed_dataset(input_path)

    print_eda_summaries(df)

    outputs = [
        plot_class_distribution(df, figures_dir / "01_class_distribution.png"),
        plot_feature_histograms(df, figures_dir / "02_feature_histograms.png"),
        plot_important_boxplots(df, figures_dir / "03_important_features_boxplots.png"),
        plot_correlation_heatmap(df, figures_dir / "04_correlation_heatmap.png"),
        plot_selected_pairplot(df, figures_dir / "05_selected_features_pairplot.png"),
        plot_class_wise_comparisons(df, figures_dir / "06_class_wise_feature_comparison.png"),
    ]

    print("\n" + "=" * 75)
    print("SAVED EDA FIGURES")
    print("=" * 75)
    for fig_path in outputs:
        print(f"  {fig_path} ({fig_path.stat().st_size:,} bytes)")
    return outputs


def main() -> int:
    try:
        run_eda()
        return 0
    except (FileNotFoundError, KeyError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
