"""Central configuration for the Dry Bean Variety Classification project."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

UCI_DATASET_URL = "https://archive.ics.uci.edu/static/public/602/dry+bean+dataset.zip"
RAW_ZIP_PATH = RAW_DATA_DIR / "dry_bean_dataset.zip"
RAW_EXCEL_PATH = RAW_DATA_DIR / "Dry_Bean_Dataset.xlsx"
PROCESSED_CSV_PATH = PROCESSED_DATA_DIR / "dry_bean_processed.csv"

BEST_MODEL_PATH = MODELS_DIR / "best_model.joblib"
MODEL_METADATA_PATH = MODELS_DIR / "model_metadata.json"
SELECTED_MODEL_PATH = MODELS_DIR / "selected_model.joblib"
SELECTED_METADATA_JOBLIB_PATH = MODELS_DIR / "selected_model_metadata.joblib"
SELECTED_METADATA_JSON_PATH = MODELS_DIR / "selected_model_metadata.json"
EVALUATION_SUMMARY_PATH = REPORTS_DIR / "evaluation_summary.json"

TARGET_COLUMN = "Class"
FEATURE_COLUMNS = [
    "Area",
    "Perimeter",
    "MajorAxisLength",
    "MinorAxisLength",
    "AspectRation",
    "Eccentricity",
    "ConvexArea",
    "EquivDiameter",
    "Extent",
    "Solidity",
    "roundness",
    "Compactness",
    "ShapeFactor1",
    "ShapeFactor2",
    "ShapeFactor3",
    "ShapeFactor4",
]

RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5
