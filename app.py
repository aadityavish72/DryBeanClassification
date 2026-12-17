"""Milestone 7: Streamlit Web Application for Dry Bean Variety Classification.

Loads the pre-trained ``models/selected_model.joblib`` pipeline and saved metadata
(never retraining at startup), validates all 16 physical feature inputs, displays
predicted bean variety with all-7-class probabilities (when supported), and
presents verified dataset statistics, EDA charts, model evaluation metrics,
confusion matrices, and feature importance diagnostics.
"""

from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    FEATURE_COLUMNS,
    FIGURES_DIR,
    PROCESSED_CSV_PATH,
    SELECTED_METADATA_JSON_PATH,
    SELECTED_MODEL_PATH,
)
from src.predict import (
    FEATURE_DESCRIPTIONS,
    get_default_input_strings,
    load_comparison_metrics,
    load_feature_importance_table,
    load_metadata,
    load_model,
    predict_bean_variety,
    validate_inputs,
)

VARIETY_NOTES = {
    "BARBUNYA": "Large mottled kidney-shaped dry bean variety.",
    "BOMBAY": "Distinctively extra-large white bean variety (largest area in dataset).",
    "CALI": "Large white bean variety similar in area to Barbunya, differentiated by shape ratios.",
    "DERMASON": "Most common small-to-medium bean variety in the dataset (26.05% of raw records).",
    "HOROZ": "Elongated bean variety with the highest median aspect ratio.",
    "SEKER": "Round, compact bean variety with high roundness and compactness.",
    "SIRA": "Medium-small bean variety closely adjacent to Dermason in size and shape.",
}


@st.cache_resource(show_spinner=False)
def get_cached_model():
    return load_model(SELECTED_MODEL_PATH)


@st.cache_data(show_spinner=False)
def get_cached_metadata():
    return load_metadata(SELECTED_METADATA_JSON_PATH)


@st.cache_data(show_spinner=False)
def get_cached_comparison():
    return load_comparison_metrics()


@st.cache_data(show_spinner=False)
def get_cached_feature_importance():
    return load_feature_importance_table()


EDA_CHARTS = {
    "1. Variety Distribution (n = 13,611)": (
        "01_class_distribution.png",
        "Class counts and percentage shares across all seven dry bean varieties.",
    ),
    "2. Histograms of All 16 Numerical Features": (
        "02_feature_histograms.png",
        "Marginal distributions and skewness across size and shape features.",
    ),
    "3. Box Plots of Key Features by Variety": (
        "03_important_features_boxplots.png",
        "Interquartile ranges and outliers ordered by median bean Area.",
    ),
    "4. Pearson Correlation Heatmap (16x16)": (
        "04_correlation_heatmap.png",
        "Highlights collinearity blocks among size features and shape ratios.",
    ),
    "5. Pair Plot of Selected Features (n = 1,750)": (
        "05_selected_features_pairplot.png",
        "Stratified pairwise scatter and KDE distributions across 5 low-redundancy traits.",
    ),
    "6. Class-Wise Violin Comparisons": (
        "06_class_wise_feature_comparison.png",
        "Distribution shapes for Area, AspectRation, Compactness, and ShapeFactor1.",
    ),
}

CONFUSION_MATRIX_FILES = {
    "Gradient Boosting": "eval_cm_gradient_boosting.png",
    "Logistic Regression": "eval_cm_logistic_regression.png",
    "Random Forest": "eval_cm_random_forest.png",
    "K-Nearest Neighbors": "eval_cm_k_nearest_neighbors.png",
    "Decision Tree": "eval_cm_decision_tree.png",
}


@st.cache_data(show_spinner=False)
def get_cached_class_distribution() -> pd.DataFrame | None:
    if not PROCESSED_CSV_PATH.exists():
        return None
    df = pd.read_csv(PROCESSED_CSV_PATH, usecols=["Class"])
    counts = df["Class"].value_counts()
    pcts = (df["Class"].value_counts(normalize=True) * 100).round(2)
    return pd.DataFrame(
        {
            "Variety": counts.index,
            "Sample Count": counts.values,
            "Share (%)": pcts.values,
            "Description": [VARIETY_NOTES.get(v, "") for v in counts.index],
        }
    )


@st.cache_data(show_spinner=False)
def get_cached_feature_summary() -> pd.DataFrame | None:
    if not PROCESSED_CSV_PATH.exists():
        return None
    df = pd.read_csv(PROCESSED_CSV_PATH, usecols=FEATURE_COLUMNS)
    summary = df.describe().T[["count", "mean", "std", "min", "50%", "max"]]
    summary.index.name = "Feature"
    return summary.reset_index()


def init_form_state(defaults: dict[str, str]) -> None:
    for col, val in defaults.items():
        key = f"input_{col}"
        if key not in st.session_state:
            st.session_state[key] = val


def reset_form_state(defaults: dict[str, str]) -> None:
    for col, val in defaults.items():
        st.session_state[f"input_{col}"] = val
    st.session_state.pop("prediction_result", None)
    st.session_state.pop("validation_errors", None)
    st.session_state.pop("validation_warnings", None)


def render_sidebar(metadata: dict) -> None:
    metrics = metadata.get("metrics") or metadata.get("best_model_metrics", {})
    model_name = metadata.get("selected_model_name") or metadata.get("best_model_name", "N/A")
    train_rows = metadata.get("train_rows") or metadata.get("trained_on_rows", 0)
    test_rows = metadata.get("test_rows") or metadata.get("tested_on_rows", 0)
    with st.sidebar:
        st.header("System Status")
        st.success(f"Loaded: `{SELECTED_MODEL_PATH.name}`")
        st.caption(
            f"Algorithm: **{model_name}** | Version: `{metadata.get('model_version', '1.0.0')}`"
        )
        st.metric("Test Accuracy", f"{metrics.get('Test Accuracy', 0.0):.2%}")
        st.metric(
            "Test Macro F1",
            f"{metrics.get('Test Macro F1', metrics.get('Test F1 (Macro)', 0.0)):.4f}",
        )
        st.metric("5-Fold CV Accuracy", f"{metrics.get('CV Accuracy Mean', 0.0):.2%}")
        st.divider()
        st.caption(
            "Dataset: Official UCI Dry Bean Dataset\n\n"
            f"Train rows: `{train_rows:,}` | "
            f"Test rows: `{test_rows:,}`"
        )


def render_prediction_tab(model, metadata: dict) -> None:
    feature_stats = metadata.get("feature_bounds") or metadata["feature_stats"]
    feature_order = metadata.get("feature_columns", FEATURE_COLUMNS)
    defaults = get_default_input_strings(feature_stats)
    init_form_state(defaults)

    st.subheader("Predict Dry Bean Variety")
    st.write(
        "Enter the 16 numerical physical measurements below (pre-filled with training-set "
        "medians) and click **Predict Variety**. Click **Reset Inputs** to restore defaults."
    )
    with st.expander("How the Prediction Workflow Works", expanded=False):
        st.markdown(
            f"""
            1. **Cached Pipeline Loading:** Loads `{SELECTED_MODEL_PATH.name}` once via `@st.cache_resource` (no retraining on startup).
            2. **Input Validation:** Checks all 16 fields for missing/non-numeric values, physical constraints (`> 0`, `Eccentricity` in `[0, 1)`, bounded ratios `<= 1`, `ConvexArea >= Area`, `MajorAxisLength >= MinorAxisLength`), and raises soft warnings if values fall outside observed training bounds.
            3. **Exact Schema Alignment:** Arranges inputs into a single-row DataFrame matching the trained pipeline's exact 16-feature order (`model.feature_names_in_`).
            4. **Preprocessing & Classification:** Executes the saved `['preprocessor', 'classifier']` Scikit-learn pipeline (`{metadata.get('selected_model_name', 'Gradient Boosting')}`) and displays class probabilities across all 7 varieties when supported.
            """
        )

    cols_per_row = 4
    for start in range(0, len(feature_order), cols_per_row):
        row_cols = st.columns(cols_per_row)
        for idx, col_name in enumerate(feature_order[start : start + cols_per_row]):
            stats = feature_stats[col_name]
            with row_cols[idx]:
                st.text_input(
                    label=col_name,
                    key=f"input_{col_name}",
                    help=(
                        f"{FEATURE_DESCRIPTIONS.get(col_name, col_name)} | "
                        f"Valid training range: [{stats['min']:.4g}, {stats['max']:.4g}]"
                    ),
                )
                st.caption(f"Range: {stats['min']:.4g} – {stats['max']:.4g}")

    btn_col1, btn_col2, _ = st.columns([1.2, 1.2, 4])
    with btn_col1:
        predict_clicked = st.button("Predict Variety", type="primary", width="stretch")
    with btn_col2:
        st.button(
            "Reset Inputs",
            on_click=reset_form_state,
            args=(defaults,),
            width="stretch",
        )

    if predict_clicked:
        raw_inputs = {col: st.session_state.get(f"input_{col}", "") for col in feature_order}
        ordered_df, errors, warnings = validate_inputs(
            raw_inputs, feature_stats, expected_order=feature_order
        )
        if errors:
            st.session_state["validation_errors"] = errors
            st.session_state.pop("validation_warnings", None)
            st.session_state.pop("prediction_result", None)
        else:
            st.session_state.pop("validation_errors", None)
            st.session_state["validation_warnings"] = warnings
            st.session_state["prediction_result"] = predict_bean_variety(model, ordered_df)

    if st.session_state.get("validation_errors"):
        st.error("Please fix the following input validation error(s) before predicting:")
        for err in st.session_state["validation_errors"]:
            st.markdown(f"- {err}")

    if st.session_state.get("validation_warnings"):
        st.warning(
            "Input value(s) are outside the observed training range. "
            "Prediction proceeded, though results near extremes may be extrapolated:\n"
            + "\n".join(f"- {w}" for w in st.session_state["validation_warnings"])
        )

    result = st.session_state.get("prediction_result")
    if result:
        predicted = result["predicted_class"]
        confidence = result.get("confidence")
        if confidence is not None:
            st.success(f"**Predicted Variety:** `{predicted}` (Confidence: **{confidence:.2%}**)")
        else:
            st.success(f"**Predicted Variety:** `{predicted}`")
        if predicted in VARIETY_NOTES:
            st.caption(VARIETY_NOTES[predicted])

        if result.get("probabilities"):
            prob_df = pd.DataFrame(result["probabilities"])
            prob_df["Probability (%)"] = (prob_df["Probability"] * 100).round(2)

            res_col1, res_col2 = st.columns([1.3, 1])
            with res_col1:
                st.markdown("**Class Probability Distribution (All 7 Varieties)**")
                chart_df = prob_df.set_index("Variety")[["Probability"]]
                st.bar_chart(chart_df, height=280)
            with res_col2:
                st.markdown("**Probability Table**")
                st.dataframe(
                    prob_df[["Variety", "Probability (%)"]],
                    hide_index=True,
                    width="stretch",
                )
        else:
            st.info("Selected estimator does not expose class probabilities.")


def render_dataset_tab(metadata: dict) -> None:
    st.subheader("Official UCI Dry Bean Dataset Overview")
    c1, c2, c3, c4 = st.columns(4)
    train_rows = metadata.get("train_rows") or metadata.get("trained_on_rows", 10834)
    test_rows = metadata.get("test_rows") or metadata.get("tested_on_rows", 2709)
    dedup_rows = metadata.get("deduplicated_total_rows", train_rows + test_rows)
    c1.metric("Raw Observations", "13,611")
    c2.metric("Deduplicated Rows", f"{dedup_rows:,}")
    c3.metric("Numerical Features", "16")
    c4.metric("Target Varieties", "7")

    st.write(
        "The dataset contains physical shape and size measurements extracted from computer-vision "
        "images of dry beans. Missing values checked across all 17 columns: **0**. "
        "Exactly **68** duplicate records were removed prior to stratified 80:20 splitting "
        f"(`{train_rows:,}` train / `{test_rows:,}` test) "
        "to prevent identical rows from appearing in both splits."
    )

    dist_df = get_cached_class_distribution()
    if dist_df is not None:
        st.markdown("**Seven Bean Varieties & Raw Dataset Distribution**")
        st.dataframe(dist_df, hide_index=True, width="stretch")

    summary_df = get_cached_feature_summary()
    if summary_df is not None:
        with st.expander("Descriptive Statistics (All 16 Numerical Features)", expanded=False):
            st.dataframe(summary_df.round(4), hide_index=True, width="stretch")

    st.divider()
    st.subheader("Exploratory Data Analysis (EDA) Visualizations")
    selected_eda_label = st.selectbox(
        "Select EDA Chart",
        options=list(EDA_CHARTS.keys()),
        key="eda_chart_selector",
    )
    eda_filename, eda_caption = EDA_CHARTS[selected_eda_label]
    eda_path = FIGURES_DIR / eda_filename
    if eda_path.exists():
        st.image(str(eda_path), caption=eda_caption, width="stretch")
    else:
        st.warning(f"EDA figure not found: `{eda_path}`. Run `python -m src.eda` to generate it.")


def render_evaluation_tab(metadata: dict) -> None:
    st.subheader("Actual Model Comparison Metrics (5-Fold CV & Untouched 20% Test Split)")
    rationale = metadata.get("selection_rationale")
    if rationale:
        st.info(rationale)

    comp_df = get_cached_comparison()
    if comp_df is not None:
        display_cols = [
            "Model",
            "Train Accuracy",
            "CV Accuracy Mean",
            "CV Accuracy Std",
            "Test Accuracy",
            "Test Macro Precision",
            "Test Macro Recall",
            "Test Macro F1",
            "Test Weighted F1",
            "Model Size (KB)",
        ]
        available_cols = [c for c in display_cols if c in comp_df.columns]
        st.dataframe(comp_df[available_cols].round(4), hide_index=True, width="stretch")
    else:
        st.warning("Model comparison CSV (`reports/model_comparison_report.csv`) not found.")

    comp_img = FIGURES_DIR / "eval_model_comparison.png"
    if comp_img.exists():
        st.image(str(comp_img), caption="Model Comparison: CV vs. Test Metrics", width="stretch")

    st.divider()
    st.subheader("Confusion Matrix Visualization (Held-Out 20% Test Set)")
    default_model = metadata.get("selected_model_name", "Gradient Boosting")
    cm_models = list(CONFUSION_MATRIX_FILES.keys())
    default_idx = cm_models.index(default_model) if default_model in cm_models else 0
    selected_cm_model = st.selectbox(
        "Select Model Confusion Matrix",
        options=cm_models,
        index=default_idx,
        key="cm_model_selector",
    )
    cm_path = FIGURES_DIR / CONFUSION_MATRIX_FILES[selected_cm_model]
    if cm_path.exists():
        st.image(
            str(cm_path),
            caption=f"{selected_cm_model} — Test Set Confusion Matrix (Counts & Row Recall %)",
            width="stretch",
        )
    else:
        st.warning(f"Confusion matrix figure not found: `{cm_path}`.")

    st.divider()
    st.subheader("Feature Importance Analysis")
    imp_img = FIGURES_DIR / "eval_feature_importance.png"
    if imp_img.exists():
        st.image(str(imp_img), caption="Random Forest vs. Gradient Boosting Feature Importance", width="stretch")

    imp_df = get_cached_feature_importance()
    if imp_df is not None:
        st.dataframe(imp_df.round(5), hide_index=True, width="stretch")


def render_project_info_tab(metadata: dict) -> None:
    st.subheader("Project Information")
    selected_name = metadata.get("selected_model_name", "Gradient Boosting")
    rationale = metadata.get(
        "selection_rationale",
        "Selected via 5-fold stratified cross-validation on training data.",
    )
    st.markdown(
        f"""
        - **Project Title:** Dry Bean Variety Classification Using Machine Learning (Summer Internship Program)
        - **Objective:** Predict one of seven dry bean varieties from 16 geometric and morphological measurements.
        - **Workflow & Leakage Prevention:**
          1. Inspected official UCI Dry Bean Dataset (`13,611` rows, `0` missing cells, `68` exact duplicates removed).
          2. Applied stratified 80:20 train-test split (`random_state=42`, `stratify=y`).
          3. Built Scikit-learn pipelines with `StandardScaler` exclusively for scale-sensitive models (Logistic Regression, KNN) and unscaled features for tree-based models (Decision Tree, Random Forest, Gradient Boosting).
          4. Validated with 5-fold stratified CV on training data and evaluated once on the untouched 20% test split.
          5. **Model Selection Decision ({selected_name}):** {rationale}
        - **Technologies:** Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, Joblib, Streamlit.
        """
    )
    st.caption(
        f"Active model artifact: `{SELECTED_MODEL_PATH}` | "
        f"Metadata: `{SELECTED_METADATA_JSON_PATH}` | "
        f"Version: `{metadata.get('model_version', '1.0.0')}` | "
        f"Pipeline steps: `{metadata.get('pipeline_steps', ['preprocessor', 'classifier'])}`"
    )


def main() -> None:
    st.set_page_config(
        page_title="Dry Bean Variety Classification",
        page_icon="🫘",
        layout="wide",
    )

    st.title("Dry Bean Variety Classification")
    st.markdown(
        "Supervised machine learning web application for classifying seven dry bean varieties "
        "from 16 physical characteristics measured from bean images."
    )

    try:
        model = get_cached_model()
        metadata = get_cached_metadata()
    except FileNotFoundError as exc:
        st.error(f"Startup Error: {exc}")
        st.stop()
    except Exception as exc:
        st.error(f"Unexpected error loading model artifacts: {exc}")
        st.stop()

    render_sidebar(metadata)

    tab_predict, tab_dataset, tab_eval, tab_info = st.tabs(
        [
            "Predict Variety",
            "Dataset & EDA",
            "Model Evaluation & CMs",
            "Project Information",
        ]
    )

    with tab_predict:
        render_prediction_tab(model, metadata)
    with tab_dataset:
        render_dataset_tab(metadata)
    with tab_eval:
        render_evaluation_tab(metadata)
    with tab_info:
        render_project_info_tab(metadata)


if __name__ == "__main__":
    main()
