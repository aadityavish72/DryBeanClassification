# Lightweight Python 3.15 image matching the local training/serialization environment
FROM python:3.15-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1 \
    MALLOC_ARENA_MAX=2 \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_SERVER_PORT=8501 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

WORKDIR /app

# Create a non-root user for running the Streamlit web server
RUN useradd --create-home --shell /bin/bash appuser

# Install runtime Python dependencies first to leverage Docker layer caching
COPY requirements-docker.txt ./
RUN pip install --no-cache-dir -r requirements-docker.txt

# Copy only runtime code, saved pipeline artifacts, and dashboard data/figures
COPY --chown=appuser:appuser app.py ./
COPY --chown=appuser:appuser src/__init__.py src/config.py src/predict.py ./src/
COPY --chown=appuser:appuser models/selected_model.joblib models/selected_model_metadata.json models/selected_model_metadata.joblib ./models/
COPY --chown=appuser:appuser data/processed/dry_bean_processed.csv ./data/processed/
COPY --chown=appuser:appuser reports/model_comparison_report.csv reports/evaluation_summary.json ./reports/
COPY --chown=appuser:appuser reports/figures/0[1-6]_*.png reports/figures/eval_*.png ./reports/figures/

USER appuser

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=3)"]

CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501"]
