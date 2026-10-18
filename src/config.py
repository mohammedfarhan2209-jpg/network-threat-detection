"""
config.py
=========
Centralized, single-source-of-truth configuration for the entire project.

Every path, hyperparameter, and constant used across the pipeline (preprocessing,
feature selection, model training, explainability, and the Streamlit dashboard)
is defined here so that behaviour can be tuned without touching business logic.

Values can be overridden via environment variables (useful for Docker /
CI / cloud deployments) while sensible defaults keep local development simple.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List


# --------------------------------------------------------------------------- #
# Project root & directory layout
# --------------------------------------------------------------------------- #
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
SAMPLE_DATA_DIR: Path = DATA_DIR / "sample"

MODELS_DIR: Path = PROJECT_ROOT / "models"
LOGS_DIR: Path = PROJECT_ROOT / "logs"
REPORTS_DIR: Path = PROJECT_ROOT / "reports"
FIGURES_DIR: Path = REPORTS_DIR / "figures"

# Ensure the directories that are written to at runtime always exist.
for _dir in (
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    SAMPLE_DATA_DIR,
    MODELS_DIR,
    LOGS_DIR,
    FIGURES_DIR,
):
    _dir.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------------------------------- #
# Artifact file paths (persisted with joblib)
# --------------------------------------------------------------------------- #
SCALER_PATH: Path = MODELS_DIR / "scaler.pkl"
LABEL_ENCODER_PATH: Path = MODELS_DIR / "label_encoder.pkl"
FEATURE_SELECTOR_PATH: Path = MODELS_DIR / "feature_selector.pkl"
SELECTED_FEATURES_PATH: Path = MODELS_DIR / "selected_features.json"

RF_MODEL_PATH: Path = MODELS_DIR / "random_forest.pkl"
XGB_MODEL_PATH: Path = MODELS_DIR / "xgboost_model.pkl"
VOTING_MODEL_PATH: Path = MODELS_DIR / "voting_ensemble.pkl"

METRICS_PATH: Path = REPORTS_DIR / "metrics.json"
CONFUSION_MATRIX_FIG: Path = FIGURES_DIR / "confusion_matrix.png"
ROC_CURVE_FIG: Path = FIGURES_DIR / "roc_curve.png"
FEATURE_IMPORTANCE_FIG: Path = FIGURES_DIR / "feature_importance.png"

SHAP_SUMMARY_FIG: Path = FIGURES_DIR / "shap_summary.png"
SHAP_CACHE_PATH: Path = MODELS_DIR / "shap_explainer_cache.pkl"

TRAINING_LOG_PATH: Path = LOGS_DIR / "training.log"
DASHBOARD_LOG_PATH: Path = LOGS_DIR / "dashboard.log"

SAMPLE_DATASET_PATH: Path = SAMPLE_DATA_DIR / "sample_traffic.csv"


# --------------------------------------------------------------------------- #
# CICIDS-2017 dataset schema constants
# --------------------------------------------------------------------------- #
# The CICIDS-2017 dataset (Sharafaldin et al., 2018, Canadian Institute for
# Cybersecurity) ships as multiple daily CSV files with 84-85 raw columns.
# Column names in the public release contain leading whitespace; we normalise
# them during ingestion (see src/data/loader.py).
TARGET_COLUMN: str = "Label"

# The 7 coarse-grained threat categories the project classifies traffic into,
# as specified in the project objectives (Slide 6).
ATTACK_CATEGORIES: List[str] = [
    "Normal",
    "DoS",
    "DDoS",
    "Port Scan",
    "Botnet",
    "Brute Force",
    "Web Attack",
]

# Mapping from raw CICIDS-2017 fine-grained labels to the 7 coarse categories
# used throughout this project. Anything not explicitly listed defaults to
# "Normal" only if it literally says BENIGN; unseen attack labels fall back
# to the closest coarse bucket via keyword matching (see preprocess.py).
RAW_LABEL_TO_CATEGORY = {
    "BENIGN": "Normal",
    "DOS HULK": "DoS",
    "DOS GOLDENEYE": "DoS",
    "DOS SLOWLORIS": "DoS",
    "DOS SLOWHTTPTEST": "DoS",
    "DDOS": "DDoS",
    "PORTSCAN": "Port Scan",
    "BOT": "Botnet",
    "FTP-PATATOR": "Brute Force",
    "SSH-PATATOR": "Brute Force",
    "WEB ATTACK - BRUTE FORCE": "Web Attack",
    "WEB ATTACK - XSS": "Web Attack",
    "WEB ATTACK - SQL INJECTION": "Web Attack",
    "INFILTRATION": "Botnet",
    "HEARTBLEED": "DoS",
}


# --------------------------------------------------------------------------- #
# Reproducibility
# --------------------------------------------------------------------------- #
RANDOM_STATE: int = int(os.getenv("RANDOM_STATE", 42))


# --------------------------------------------------------------------------- #
# Preprocessing configuration
# --------------------------------------------------------------------------- #
@dataclass
class PreprocessingConfig:
    """Settings controlling data cleaning, scaling, and class balancing."""

    drop_duplicate_rows: bool = True
    clip_infinite_values: bool = True
    missing_value_strategy: str = "median"  # "median" | "mean" | "drop"
    test_size: float = 0.2
    validation_size: float = 0.1  # carved out of the training split
    apply_smote: bool = True
    smote_k_neighbors: int = 5
    # Cap SMOTE target size per minority class relative to the majority class
    # to avoid pathological oversampling on tiny classes.
    smote_sampling_strategy: str = "auto"
    random_state: int = RANDOM_STATE


@dataclass
class FeatureSelectionConfig:
    """Settings controlling SelectKBest-based dimensionality reduction."""

    method: str = "f_classif"  # "f_classif" | "mutual_info_classif"
    top_k: int = 30


@dataclass
class RandomForestConfig:
    n_estimators: int = 100
    max_depth: int | None = 20
    min_samples_split: int = 4
    min_samples_leaf: int = 2
    max_features: str = "sqrt"
    class_weight: str = "balanced"
    n_jobs: int = -1
    random_state: int = RANDOM_STATE


@dataclass
class XGBoostConfig:
    n_estimators: int = 200
    max_depth: int = 8
    learning_rate: float = 0.1
    subsample: float = 0.9
    colsample_bytree: float = 0.9
    objective: str = "multi:softprob"
    eval_metric: str = "mlogloss"
    tree_method: str = "hist"
    n_jobs: int = -1
    random_state: int = RANDOM_STATE


@dataclass
class TrainingConfig:
    cv_folds: int = 5
    voting: str = "soft"
    # Relative weight given to RF vs XGBoost inside the VotingClassifier.
    voting_weights: List[int] = field(default_factory=lambda: [1, 1])
    n_jobs: int = -1


preprocessing_config = PreprocessingConfig()
feature_selection_config = FeatureSelectionConfig()
random_forest_config = RandomForestConfig()
xgboost_config = XGBoostConfig()
training_config = TrainingConfig()


# --------------------------------------------------------------------------- #
# Performance targets (from project proposal, Slide 13)
# --------------------------------------------------------------------------- #
TARGET_ACCURACY: float = 0.80
TARGET_INFERENCE_LATENCY_SECONDS: float = 1.0

# Chunk size used when streaming very large raw CICIDS-2017 CSV files so that
# the full 2.8M-row dataset can be ingested on machines with limited RAM
# (see Slide 19, "Challenges and Solutions").
CSV_CHUNK_SIZE: int = 250_000
