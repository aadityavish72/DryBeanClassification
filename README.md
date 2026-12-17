# Dry Bean Variety Classification Using Machine Learning

A production-ready, leakage-free supervised machine learning system, interactive Streamlit dashboard, and Dockerized inference service that classifies seven dry bean varieties from 16 morphological physical measurements.

Developed for the **Summer Internship Program (SIP)** using the official [UCI Dry Bean Dataset](https://archive.ics.uci.edu/dataset/602/dry+bean+dataset).

---

## 1. Project Architecture

```text
UCI Dry Bean Dataset (.xlsx, 13,611 rows)
        │
        ▼
[src/data_loader.py & src/data_preprocessing.py]
  ├─ Schema validation, 0 missing cells check, 68 exact duplicates logged
  └─ Exports clean CSV -> data/processed/dry_bean_processed.csv
        │
        ▼
[src/eda.py & notebooks/exploratory_analysis.ipynb]
  └─ Summary statistics, collinearity check, 6 EDA charts -> reports/figures/01–06_*.png
        │
        ▼
[src/preprocessing.py]
  ├─ Removes 68 exact duplicates -> 13,543 rows (prevents split leakage)
  ├─ Separates 16 ordered features (X) & target "Class" (y)
  ├─ Stratified 80:20 split (random_state=42) -> 10,834 train / 2,709 test
  └─ Model-specific ColumnTransformers (StandardScaler for Linear/KNN; passthrough for Trees)
        │
        ▼
[src/train.py]  ──(5-Fold Stratified CV on X_train ONLY)──►  models/trained/*.joblib
        │
        ▼
[src/evaluate.py]
  ├─ Evaluates all 5 pipelines once on untouched X_test (2,709 rows)
  ├─ Selects final model strictly via training-set 5-Fold CV Accuracy
  └─ Saves complete pipeline -> models/selected_model.joblib + versioned metadata
        │
        ▼
[src/predict.py + app.py]  ◄──(Cached @st.cache_resource; zero startup retraining)──►  [Dockerfile -> :8501]
```

### Repository Structure & File Purposes

```text
DryBeanClassification/
├── app.py                              # Multi-tab Streamlit academic ML dashboard (port 8501)
├── Dockerfile                          # Lightweight python:3.15-slim non-root container image
├── .dockerignore                       # Excludes .venv, raw data, tests, and unused binaries
├── .gitignore                          # Excludes .env, .venv, __pycache__, datasets, binaries & plots
├── requirements.txt                    # Python dependencies
├── README.md                           # Project documentation, metrics, setup & Docker guide
├── data/
│   ├── raw/                            # Official UCI archive & Dry_Bean_Dataset.xlsx (gitignored)
│   └── processed/                      # Cleaned & deduplicated CSVs (gitignored)
├── models/
│   ├── selected_model.joblib           # Production ['preprocessor', 'classifier'] pipeline
│   ├── selected_model_metadata.json    # Version, environment, feature bounds & evaluation metrics
│   ├── selected_model_metadata.joblib  # Joblib copy of selected model metadata
│   ├── preprocessing_info.json         # Training-only StandardScaler params & split proportions
│   └── trained/                        # Individual fitted pipelines for all 5 algorithms (gitignored)
├── notebooks/
│   └── exploratory_analysis.ipynb      # Notebook mirroring src/eda.py
├── reports/
│   ├── cv_training_summary.json        # 5-fold stratified CV scores recorded on X_train
│   ├── evaluation_summary.json         # Feature importance & evaluation summary JSON
│   ├── model_comparison_report.csv     # Verified CV & untouched test metrics for all 5 models
│   └── figures/                        # Generated EDA, confusion matrix & feature importance PNGs
├── src/
│   ├── __init__.py
│   ├── config.py                       # Paths, UCI URL, canonical 16-feature order & split constants
│   ├── data_loader.py                  # Official UCI archive downloader & schema verifier
│   ├── data_preprocessing.py           # Dataset inspection & cleaned CSV exporter
│   ├── eda.py                          # Exploratory analysis & 6 publication-ready charts
│   ├── preprocessing.py                # Deduplication, stratified split & leakage-free preprocessors
│   ├── train.py                        # 5-fold stratified CV training for all 5 classifiers
│   ├── evaluate.py                     # Test-set evaluation, CMs, feature importance & CV selection
│   ├── train_evaluate.py               # Legacy combined training/evaluation runner
│   ├── predict.py                      # Input validation (hard errors vs. soft warnings) & inference
│   └── verify_saved_model.py           # Standalone script verifying saved vs. original model parity
└── tests/
    ├── test_data_loader.py             # Raw dataset schema & figure artifact checks
    ├── test_preprocessing.py           # Split stratification, leakage prevention & column order tests
    ├── test_predict.py                 # 7-class inference, validation errors & extreme-range warnings
    ├── test_saved_model.py             # Pipeline completeness, versioning & proba fallback tests
    └── test_app.py                     # Streamlit AppTest checks across all 4 tabs & selectors
```

---

## 2. Dataset & Preprocessing Summary

- **Source:** Official [UCI Dry Bean Dataset](https://archive.ics.uci.edu/dataset/602/dry+bean+dataset) (`Dry_Bean_Dataset.xlsx`)
- **Raw Records:** `13,611` observations × `17` columns (`0` missing cells)
- **Deduplication:** `68` exact duplicate rows removed before splitting (`13,611` → **`13,543`** rows) so identical records cannot appear in both train and test sets
- **Stratified 80:20 Split (`random_state=42`, `stratify=y`):** `10,834` training rows / `2,709` untouched test rows
- **Canonical 16 Features:** `Area`, `Perimeter`, `MajorAxisLength`, `MinorAxisLength`, `AspectRation`, `Eccentricity`, `ConvexArea`, `EquivDiameter`, `Extent`, `Solidity`, `roundness`, `Compactness`, `ShapeFactor1`, `ShapeFactor2`, `ShapeFactor3`, `ShapeFactor4`
- **7 Target Varieties (`Class`):** `DERMASON` (`26.05%`), `SIRA` (`19.37%`), `SEKER` (`14.89%`), `HOROZ` (`14.17%`), `CALI` (`11.98%`), `BARBUNYA` (`9.71%`), `BOMBAY` (`3.84%`)

---

## 3. Machine Learning Algorithms & Methodology

All five classifiers are wrapped inside Scikit-learn `Pipeline` objects using `ColumnTransformer` (`set_output(transform="pandas")`) to preserve exact feature names and prevent data leakage:

1. **Logistic Regression (`StandardScaler` + Multinomial `max_iter=2000`):** Learns linear decision boundaries across standardized measurements. Highly stable (`0.0030` CV std) and fastest to retrain (`2.53 s`).
2. **K-Nearest Neighbors (`StandardScaler` + `n_neighbors=7`, `weights="distance"`):** Classifies beans by inverse-distance weighted neighbors in scaled 16D feature space. Scaling prevents `Area` (`20,420–254,616`) from dominating small shape ratios (`0.0006–0.9997`).
3. **Decision Tree (Unscaled `passthrough`, `max_depth=12`, `min_samples_leaf=5`):** Interpretable rule-based baseline insensitive to feature scale.
4. **Random Forest (Unscaled `passthrough`, `n_estimators=150`, `min_samples_leaf=2`):** Bagged ensemble reducing single-tree variance across correlated size and shape traits.
5. **Gradient Boosting (Unscaled `passthrough`, `n_estimators=100`, `learning_rate=0.1`, `max_depth=3`):** Sequential stage-wise tree boosting that corrects subtle boundary errors (e.g., `SIRA` vs. `DERMASON` and `BARBUNYA` vs. `CALI`).

---

## 4. Actual Evaluation Results (`n_test = 2,709`)

All metrics below are directly recorded in [reports/model_comparison_report.csv](reports/model_comparison_report.csv) and [reports/cv_training_summary.json](reports/cv_training_summary.json):

| Model | Scaling | Train Acc | 5-Fold CV Acc (Mean ± Std) | Test Acc | Test Macro Precision | Test Macro Recall | Test Macro F1 | Test Weighted F1 | Model Size |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Gradient Boosting** *(Selected)* | None | 0.9649 | **0.9272 ± 0.0060** | **0.9195** | **0.9321** | 0.9288 | **0.9303** | **0.9195** | 240.86 KB |
| Random Forest | None | 0.9886 | 0.9244 ± 0.0056 | 0.9162 | 0.9296 | 0.9265 | 0.9278 | 0.9161 | 3,543.15 KB |
| Logistic Regression | `StandardScaler` | 0.9260 | 0.9243 ± 0.0030 | 0.9192 | 0.9307 | **0.9300** | 0.9302 | 0.9193 | **2.76 KB** |
| K-Nearest Neighbors | `StandardScaler` | 1.0000 | 0.9240 ± 0.0055 | 0.9136 | 0.9268 | 0.9237 | 0.9250 | 0.9138 | 1,310.28 KB |
| Decision Tree | None | 0.9571 | 0.9082 ± 0.0055 | 0.9073 | 0.9211 | 0.9206 | 0.9208 | 0.9072 | 18.93 KB |

### Model Selection & Error Analysis
- **Model Selection Decision:** **Gradient Boosting (`v1.0.0`)** was selected strictly using **training-set 5-fold CV accuracy (`0.9272 ± 0.0060`)** within a lightweight footprint (`240.86 KB`), avoiding test-set leakage into selection. On the untouched test split it also led in **Test Accuracy (`0.9195`)**, **Test Macro F1 (`0.9303`)**, and **Test Weighted F1 (`0.9195`)**.
- **Per-Class Findings:** `BOMBAY` achieved `1.0000` precision and recall (`104/104`). Most misclassifications occurred between `SIRA` and `DERMASON` (`49` `SIRA` → `DERMASON`, `42` `DERMASON` → `SIRA`), consistent with overlapping distributions in EDA.
- **Multicollinearity & Feature Importance:** Strong correlations exist among size features (`Area` ↔ `ConvexArea`, `r = +0.9999`) and shape ratios (`Compactness` ↔ `ShapeFactor3`, `r = +0.9987`). Top permutation-importance features on `X_test` are `Eccentricity` (`0.2385`), `ShapeFactor3` (`0.1827`), `AspectRation` (`0.1685`), and `roundness` (`0.1048`), while Gradient Boosting native impurity splits prioritize `Compactness` (`0.1938`), `ShapeFactor1` (`0.1213`), and `ShapeFactor3` (`0.1136`).

---

## 5. Local Installation & Execution (Windows PowerShell)

### 1. Clone & Set Up Virtual Environment
```powershell
git clone <your-github-repo-url>
cd DryBeanClassification

python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
*(If PowerShell blocks script execution, run `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned` once before activating.)*

### 2. Run the ML Pipeline Step by Step
```powershell
# 1. Download & verify official UCI dataset into data/raw/
python -m src.data_loader --download

# 2. Inspect dataset & export data/processed/dry_bean_processed.csv
python -m src.data_preprocessing

# 3. Generate summary stats & 6 EDA charts in reports/figures/
python -m src.eda

# 4. Verify preprocessing pipelines & stratified 80:20 split
python -m src.preprocessing

# 5. Train all 5 models with 5-fold stratified CV on X_train
python -m src.train

# 6. Evaluate on X_test, export CMs/CSV & save selected_model.joblib
python -m src.evaluate

# 7. Verify saved model parity against original fitted pipeline (no retraining)
python -m src.verify_saved_model
```

### 3. Run Automated Tests & Launch Streamlit Locally
```powershell
# Run all 17 unit & Streamlit AppTest checks
python -m unittest discover -s tests -v

# Start the Streamlit dashboard at http://localhost:8501
streamlit run app.py
```

---

## 6. Docker Setup & Execution

The container uses `python:3.15-slim` as a non-root user (`appuser`), copies only the pre-trained pipeline and runtime dashboard assets (`24` files, `6.75 MB` payload), and binds Streamlit to `0.0.0.0:8501` without retraining on startup.

```powershell
# Build the image
docker build -t dry-bean-classifier:latest .

# Run in foreground (Ctrl+C to stop)
docker run --rm -p 8501:8501 --name dry-bean-app dry-bean-classifier:latest

# Or run detached in background
docker run -d -p 8501:8501 --name dry-bean-app dry-bean-classifier:latest
```

Verify health, inspect logs, or stop the container:
```powershell
curl.exe -i http://localhost:8501/_stcore/health
docker logs dry-bean-app
docker stop dry-bean-app
docker rm dry-bean-app
```

Open **http://localhost:8501** in your browser.

---

## 7. Input Validation & Automated Testing

- **Validation ([src/predict.py](src/predict.py)):** Separates **hard physical/numeric errors** (missing values, non-numeric/non-finite inputs, values `<= 0`, `Eccentricity` outside `[0, 1)`, unit ratios `> 1.0`, `AspectRation < 1.0`, `ConvexArea < Area`, `MajorAxisLength < MinorAxisLength`) from **soft training-range warnings** (`st.warning`), allowing legitimate extreme beans to predict cleanly.
- **Test Suite (`tests/`):** `17/17` `unittest` cases covering dataset loading, preprocessing leakage/stratification, saved model parity (`2,709/2,709` identical test predictions), 7-class inference, validation boundaries, and all 4 Streamlit tabs/selectors.

---

## 8. Screenshots & Visualizations

### Generated EDA & Model Evaluation Figures (`reports/figures/`)
Run `python -m src.eda` and `python -m src.evaluate` to populate all local charts:
- **EDA Charts:** `01_class_distribution.png`, `02_feature_histograms.png`, `03_important_features_boxplots.png`, `04_correlation_heatmap.png`, `05_selected_features_pairplot.png`, `06_class_wise_feature_comparison.png`
- **Evaluation Charts:** `eval_model_comparison.png`, `eval_feature_importance.png`, and per-model confusion matrices (`eval_cm_gradient_boosting.png`, `eval_cm_logistic_regression.png`, `eval_cm_random_forest.png`, `eval_cm_k_nearest_neighbors.png`, `eval_cm_decision_tree.png`)

### Streamlit Application Screenshots
*(Place captured screenshots of the running dashboard in `docs/screenshots/` if you want them rendered directly on GitHub.)*

| Dashboard View | Description |
| :--- | :--- |
| **Predict Variety** | 16-feature input grid, prediction workflow explainer, validation banners, predicted class & 7-class probability bar chart |
| **Dataset & EDA** | UCI dataset metrics, 7-variety breakdown, descriptive stats expander, and interactive EDA chart selector |
| **Model Evaluation & CMs** | CV-based selection rationale, 5-model comparison table/chart, confusion matrix selector, and feature importance |
| **Project Information** | SIP project objective, leakage-free workflow summary, active artifact path, version, and pipeline steps |
