"""Milestone 2: Dataset Inspection and Initial Preprocessing.

Loads the official UCI Dry Bean Excel dataset from ``data/raw/Dry_Bean_Dataset.xlsx``
without modifying the original file, prints comprehensive inspection diagnostics,
and writes a clean CSV copy to ``data/processed/dry_bean_processed.csv``.
"""

from __future__ import annotations

from pathlib import Path
import sys
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import PROCESSED_CSV_PATH, RAW_EXCEL_PATH, TARGET_COLUMN

RAW_DATA_PATH = RAW_EXCEL_PATH
PROCESSED_DATA_PATH = PROCESSED_CSV_PATH


def load_raw_dataset(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Load the original UCI Dry Bean Excel file in read-only mode."""
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset file not found at: {path}\n"
            "Please place the official 'Dry_Bean_Dataset.xlsx' file inside 'data/raw/' "
            "and re-run this script."
        )
    return pd.read_excel(path, engine="openpyxl")


def inspect_dataset(df: pd.DataFrame, target_col: str = TARGET_COLUMN) -> None:
    """Print dataset structure, quality checks, and target class distribution."""
    print("=" * 70)
    print("1. DATASET SHAPE (ROWS, COLUMNS)")
    print("=" * 70)
    rows, cols = df.shape
    print(f"Rows: {rows:,} | Columns: {cols}")

    print("\n" + "=" * 70)
    print("2. COLUMN NAMES")
    print("=" * 70)
    for idx, col in enumerate(df.columns, start=1):
        print(f"{idx:2d}. {col}")

    print("\n" + "=" * 70)
    print("3. FIRST FIVE RECORDS")
    print("=" * 70)
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 140)
    print(df.head(5))

    print("\n" + "=" * 70)
    print("4. DATA TYPES")
    print("=" * 70)
    print(df.dtypes)

    print("\n" + "=" * 70)
    print("5. MISSING VALUES CHECK")
    print("=" * 70)
    missing_counts = df.isna().sum()
    print(missing_counts)
    print(f"Total missing cells: {int(missing_counts.sum())}")

    print("\n" + "=" * 70)
    print("6. DUPLICATE RECORDS CHECK")
    print("=" * 70)
    duplicate_count = int(df.duplicated().sum())
    print(f"Exact duplicate rows: {duplicate_count}")

    if target_col not in df.columns:
        raise KeyError(f"Expected target column '{target_col}' not found in dataset.")

    print("\n" + "=" * 70)
    print("7. UNIQUE TARGET CLASSES")
    print("=" * 70)
    unique_classes = sorted(df[target_col].astype(str).unique().tolist())
    print(f"Number of unique classes: {len(unique_classes)}")
    print(f"Classes: {unique_classes}")

    print("\n" + "=" * 70)
    print("8. CLASS DISTRIBUTION")
    print("=" * 70)
    counts = df[target_col].value_counts()
    percentages = (df[target_col].value_counts(normalize=True) * 100).round(2)
    distribution = pd.DataFrame({"Count": counts, "Percentage (%)": percentages})
    print(distribution)


def save_processed_dataset(
    df: pd.DataFrame,
    output_path: Path = PROCESSED_DATA_PATH,
    target_col: str = TARGET_COLUMN,
) -> pd.DataFrame:
    """Standardize whitespace without dropping records and save to processed CSV."""
    cleaned_df = df.copy()
    cleaned_df.columns = [str(col).strip() for col in cleaned_df.columns]
    if target_col in cleaned_df.columns:
        cleaned_df[target_col] = cleaned_df[target_col].astype(str).str.strip()

    # Note: All rows are preserved at this inspection stage.
    # No records are removed without verifying duplicate/outlier impact first.
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned_df.to_csv(output_path, index=False)
    print("\n" + "=" * 70)
    print("9. PROCESSED CSV EXPORT")
    print("=" * 70)
    print(f"Saved processed CSV to: {output_path}")
    print(f"Exported shape: {cleaned_df.shape[0]:,} rows x {cleaned_df.shape[1]} columns")
    return cleaned_df


def main() -> int:
    try:
        df = load_raw_dataset()
        inspect_dataset(df)
        save_processed_dataset(df)
        return 0
    except (FileNotFoundError, KeyError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
