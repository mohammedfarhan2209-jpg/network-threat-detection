# =============================================================================
# Network Traffic Monitoring and Threat Identification — Dockerfile
# =============================================================================
# Multi-stage build producing a lean image that serves the Streamlit
# dashboard. Model training is expected to run once (locally or in CI) with
# artifacts baked into / mounted onto the image — see README.md for both
# workflows.
# =============================================================================

FROM python:3.11-slim AS base

# Prevent Python from writing .pyc files and buffering stdout/stderr,
# which keeps container logs real-time and the image lean.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# System dependencies required by scikit-learn / xgboost / matplotlib wheels.
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies first to leverage Docker layer caching.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application source.
COPY . .

# Ensure runtime directories exist even if .gitkeep files were excluded.
RUN mkdir -p data/raw data/processed data/sample models logs reports/figures

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')" || exit 1

# Default command: launch the Streamlit dashboard.
# (Run `docker run <image> python -m src.pipeline --use-synthetic` separately
# to train a model before the dashboard has artifacts to serve, or use
# docker-compose which wires this up automatically.)
CMD ["streamlit", "run", "dashboard/app.py", "--server.port=8501", "--server.address=0.0.0.0"]
