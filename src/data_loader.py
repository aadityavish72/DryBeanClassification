"""Milestone 1: Official UCI Dry Bean Dataset Downloader and Loader."""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import sys
import zipfile

import pandas as pd
import requests

from src.config import (
    FEATURE_COLUMNS,
    RAW_DATA_DIR,
    RAW_EXCEL_PATH,
    RAW_ZIP_PATH,
    TARGET_COLUMN,
    UCI_DATASET_URL,
)


def download_uci_dataset(
    url: str = UCI_DATASET_URL,
    zip_path: Path = RAW_ZIP_PATH,
    excel_path: Path = RAW_EXCEL_PATH,
) -> Path:
    """Download the official UCI Dry Bean zip archive and extract Dry_Bean_Dataset.xlsx.

    Does not overwrite an existing Dry_Bean_Dataset.xlsx file.
    """
    if excel_path.exists():
        print(f"Dataset already present at: {excel_path}")
        return excel_path

    raw_dir = excel_path.parent
    raw_dir.mkdir(parents=True, exist_ok=True)

    print(f"Downloading official UCI Dry Bean Dataset from:\n  {url}")
    response = requests.get(url, timeout=60)
    response.raise_for_status()
    zip_path.write_bytes(response.content)
    print(f"Saved archive to: {zip_path} ({zip_path.stat().st_size:,} bytes)")

    with zipfile.ZipFile(zip_path, "r") as archive:
        excel_members = [
            name for name in archive.namelist()
            if Path(name).name == "Dry_Bean_Dataset.xlsx"
        ]
        if not excel_members:
            raise FileNotFoundError(
                "Could not find 'Dry_Bean_Dataset.xlsx' inside the downloaded UCI archive."
            )

        member_name = excel_members[0]
        with archive.open(member_name) as src_file, excel_path.open("wb") as dst_file:
            shutil.copyfileobj(src_file, dst_file)

    print(f"Extracted Excel dataset to: {excel_path} ({excel_path.stat().st_size:,} bytes)")
    return excel_path


def load_raw_dataset(excel_path: Path = RAW_EXCEL_PATH) -> pd.DataFrame:
    """Load the raw Dry Bean Excel file in read-only mode."""
    if not excel_path.exists():
        raise FileNotFoundError(
            f"Raw dataset not found at: {excel_path}. "
            "Run with '--download' to fetch the official UCI archive."
        )
    return pd.read_excel(excel_path, engine="openpyxl")


def verify_dataset(df: pd.DataFrame) -> dict:
    """Verify expected shape, columns, missing values, duplicates, and classes."""
    expected_columns = FEATURE_COLUMNS + [TARGET_COLUMN]
    actual_columns = list(df.columns)
    missing_cols = [col for col in expected_columns if col not in actual_columns]
    extra_cols = [col for col in actual_columns if col not in expected_columns]

    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "actual_columns": actual_columns,
        "missing_expected_columns": missing_cols,
        "extra_columns": extra_cols,
        "total_missing_cells": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "unique_classes": sorted(df[TARGET_COLUMN].astype(str).unique().tolist())
        if TARGET_COLUMN in df.columns
        else [],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Download and verify UCI Dry Bean Dataset.")
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download the official UCI archive if Dry_Bean_Dataset.xlsx is missing.",
    )
    args = parser.parse_args()

    try:
        if args.download:
            download_uci_dataset()
        df = load_raw_dataset()
        summary = verify_dataset(df)
        print("Dataset verification summary:")
        for key, value in summary.items():
            print(f"  {key}: {value}")
        return 0
    except (requests.RequestException, zipfile.BadZipFile, FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
