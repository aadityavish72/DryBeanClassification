"""Milestone 7: Validation and Inference Helpers for Dry Bean Classification.

Loads the serialized ``selected_model.joblib`` pipeline and
``selected_model_metadata.json`` (without retraining), strictly validates user
inputs (missing, non-numeric, non-finite, geometric, and out-of-range checks),
preserves exact training feature ordering, and computes class predictions and
probabilities for all seven varieties (when supported).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from src.config import (
    EVALUATION_SUMMARY_PATH,
    FEATURE_COLUMNS,
    REPORTS_DIR,
    SELECTED_METADATA_JOBLIB_PATH,
    SELECTED_METADATA_JSON_PATH,
    SELECTED_MODEL_PATH,
)

MODEL_COMPARISON_CSV_PATH = REPORTS_DIR / "model_comparison_report.csv"

FEATURE_DESCRIPTIONS: dict[str, str] = {
    "Area": "Pixel area of the bean zone",
    "Perimeter": "Boundary circumference length",
    "MajorAxisLength": "Longest line across the bean",
    "MinorAxisLength": "Longest perpendicular line",
    "AspectRation": "MajorAxisLength / MinorAxisLength",
    "Eccentricity": "Ellipse eccentricity in [0, 1)",
    "ConvexArea": "Pixels in smallest convex hull",
    "EquivDiameter": "Equivalent circle diameter",
    "Extent": "Area / bounding box area",
    "Solidity": "Area / ConvexArea (convexity)",
    "roundness": "Circularity (4*pi*Area / P^2)",
    "Compactness": "EquivDiameter / MajorAxisLength",
    "ShapeFactor1": "MajorAxisLength / Area",
    "ShapeFactor2": "MinorAxisLength / Area",
    "ShapeFactor3": "Area / (pi/4 * MajorAxisLength^2)",
    "ShapeFactor4": "Area / (pi/4 * Major * Minor)",
}


def load_model(model_path: Path = SELECTED_MODEL_PATH) -> Any:
    """Load the saved preprocessing + classification pipeline without retraining."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model file not found at: {model_path}. "
            "Run 'python -m src.train' and 'python -m src.evaluate' first."
        )
    model = joblib.load(model_path)
    if not hasattr(model, "predict"):
        raise ValueError(f"Loaded object from {model_path} does not implement 'predict'.")
    if hasattr(model, "feature_names_in_") and list(model.feature_names_in_) != FEATURE_COLUMNS:
        raise ValueError(
            f"Loaded model feature order {list(model.feature_names_in_)} does not match "
            f"canonical FEATURE_COLUMNS {FEATURE_COLUMNS}."
        )
    return model


def load_metadata(metadata_path: Path = SELECTED_METADATA_JSON_PATH) -> dict[str, Any]:
    """Load saved feature statistics, class labels, version, and evaluation metadata."""
    if metadata_path.exists():
        if metadata_path.suffix == ".joblib":
            return joblib.load(metadata_path)
        return json.loads(metadata_path.read_text(encoding="utf-8"))
    if SELECTED_METADATA_JOBLIB_PATH.exists():
        return joblib.load(SELECTED_METADATA_JOBLIB_PATH)
    raise FileNotFoundError(
        f"Model metadata file not found at: {metadata_path}. "
        "Run 'python -m src.evaluate' first."
    )


def load_comparison_metrics(csv_path: Path = MODEL_COMPARISON_CSV_PATH) -> pd.DataFrame | None:
    """Load actual test & CV comparison metrics generated in Milestone 6."""
    if not csv_path.exists():
        return None
    return pd.read_csv(csv_path)


def load_feature_importance_table(summary_path: Path = EVALUATION_SUMMARY_PATH) -> pd.DataFrame | None:
    """Load actual feature importance table recorded during training/evaluation."""
    if not summary_path.exists():
        return None
    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    records = payload.get("feature_importance")
    if not records:
        return None
    return pd.DataFrame(records)


def get_default_input_strings(feature_stats: dict[str, dict[str, float]]) -> dict[str, str]:
    """Return formatted training-median strings as safe initial form defaults."""
    defaults: dict[str, str] = {}
    for col in FEATURE_COLUMNS:
        median_val = float(feature_stats[col]["median"])
        if col in {"Area", "ConvexArea"}:
            defaults[col] = f"{median_val:.1f}"
        elif col in {"Perimeter", "MajorAxisLength", "MinorAxisLength", "EquivDiameter"}:
            defaults[col] = f"{median_val:.4f}"
        else:
            defaults[col] = f"{median_val:.6f}"
    return defaults


UNIT_BOUNDED_RATIOS = {
    "Extent",
    "Solidity",
    "roundness",
    "Compactness",
    "ShapeFactor3",
    "ShapeFactor4",
}


def validate_inputs(
    raw_inputs: dict[str, Any],
    feature_stats: dict[str, dict[str, float]],
    expected_order: list[str] = FEATURE_COLUMNS,
) -> tuple[pd.DataFrame | None, list[str], list[str]]:
    """Validate all 16 inputs into (ordered_df, hard_errors, soft_warnings).

    Hard errors reject missing, non-numeric, non-finite, or physically impossible
    inputs. Values that are physically valid but fall outside the observed
    training-set ``[min, max]`` range produce soft warnings so legitimate extreme
    test samples can still be predicted.
    """
    errors: list[str] = []
    warnings: list[str] = []
    parsed: dict[str, float] = {}

    for col in expected_order:
        raw_val = raw_inputs.get(col)
        if raw_val is None or (isinstance(raw_val, str) and raw_val.strip() == ""):
            errors.append(f"**{col}**: Missing value. Please enter a numeric value.")
            continue

        try:
            num_val = float(str(raw_val).strip())
        except (TypeError, ValueError):
            errors.append(f"**{col}**: `{raw_val}` is not a valid number.")
            continue

        if not math.isfinite(num_val):
            errors.append(f"**{col}**: Value must be finite (cannot be NaN or Infinity).")
            continue

        # Hard physical bounds
        if col == "Eccentricity":
            if num_val < 0.0 or num_val >= 1.0:
                errors.append(
                    f"**{col}**: Value `{num_val}` must be in [0, 1) for a closed ellipse."
                )
                continue
        elif num_val <= 0.0:
            errors.append(f"**{col}**: Value ({num_val}) must be strictly positive (> 0).")
            continue

        if col in UNIT_BOUNDED_RATIOS and num_val > 1.0:
            errors.append(
                f"**{col}**: Ratio value `{num_val}` cannot exceed 1.0."
            )
            continue

        if col == "AspectRation" and num_val < 1.0:
            errors.append(
                f"**{col}**: Aspect ratio (`MajorAxisLength / MinorAxisLength`) must be >= 1.0."
            )
            continue

        # Soft training-range check (warns instead of blocking legitimate extreme beans)
        stats = feature_stats.get(col)
        if stats is not None:
            min_v = float(stats["min"])
            max_v = float(stats["max"])
            if num_val < min_v or num_val > max_v:
                warnings.append(
                    f"**{col}**: Value `{num_val:.6g}` is outside observed training range "
                    f"[{min_v:.6g}, {max_v:.6g}]; prediction may involve extrapolation."
                )

        parsed[col] = num_val

    # Physical consistency checks when relevant fields parsed successfully
    if "Area" in parsed and "ConvexArea" in parsed and parsed["ConvexArea"] < parsed["Area"]:
        errors.append(
            f"**ConvexArea** ({parsed['ConvexArea']:.2f}) cannot be smaller than "
            f"**Area** ({parsed['Area']:.2f})."
        )
    if (
        "MajorAxisLength" in parsed
        and "MinorAxisLength" in parsed
        and parsed["MajorAxisLength"] < parsed["MinorAxisLength"]
    ):
        errors.append(
            f"**MajorAxisLength** ({parsed['MajorAxisLength']:.4f}) cannot be smaller than "
            f"**MinorAxisLength** ({parsed['MinorAxisLength']:.4f})."
        )

    if errors:
        return None, errors, []

    ordered_df = pd.DataFrame([[parsed[col] for col in expected_order]], columns=expected_order)
    return ordered_df, [], warnings


def predict_bean_variety(model: Any, input_df: pd.DataFrame) -> dict[str, Any]:
    """Run inference with the loaded pipeline and return class probabilities if supported."""
    if hasattr(model, "feature_names_in_"):
        input_df = input_df[list(model.feature_names_in_)]

    predicted_class = str(model.predict(input_df)[0])
    supports_probabilities = hasattr(model, "predict_proba")
    if supports_probabilities:
        probs = model.predict_proba(input_df)[0]
        classes = [str(c) for c in model.classes_]
        prob_rows = sorted(
            [{"Variety": cls_name, "Probability": float(p)} for cls_name, p in zip(classes, probs)],
            key=lambda item: item["Probability"],
            reverse=True,
        )
        confidence: float | None = prob_rows[0]["Probability"] if prob_rows else None
    else:
        prob_rows = []
        confidence = None

    return {
        "predicted_class": predicted_class,
        "confidence": confidence,
        "supports_probabilities": supports_probabilities,
        "probabilities": prob_rows,
    }
