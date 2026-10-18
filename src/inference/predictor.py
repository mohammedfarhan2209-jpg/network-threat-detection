"""
predictor.py
============
Module 4: Anomaly and Threat Classification (Slide 18).

`ThreatPredictor` loads every persisted artifact (MinMaxScaler, LabelEncoder,
SelectKBest feature selector, and the trained Voting Ensemble `.pkl` model)
exactly once, then exposes a single `predict()` entry point that takes a raw
(unscaled, un-selected) CICIDS-2017-schema dataframe — such as a
user-uploaded CSV in the Streamlit dashboard — and returns per-flow threat
classifications with confidence scores.

This mirrors Slide 16's documented data flow:

    CSV Upload -> Preprocessing -> Feature Selection -> Model Inference
    -> SHAP Analysis -> Dashboard Display
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.config import (
    FEATURE_SELECTOR_PATH,
    LABEL_ENCODER_PATH,
    SCALER_PATH,
    SELECTED_FEATURES_PATH,
    VOTING_MODEL_PATH,
)
from src.data.schema import CICIDS_FEATURE_COLUMNS
from src.exceptions import ArtifactNotFoundError, InferenceError
from src.features.selector import FeatureSelector
from src.logger import get_logger
from src.models.train import load_voting_ensemble
from src.preprocessing.preprocess import DataPreprocessor

logger = get_logger(__name__)


@dataclass
class PredictionBatch:
    """Container for a batch inference result."""

    predictions: list[str]
    confidence: list[float]
    class_probabilities: pd.DataFrame
    selected_features: pd.DataFrame  # scaled + feature-selected input actually fed to the model
    inference_time_seconds: float


class ThreatPredictor:
    """
    Production inference wrapper. Loads the fitted scaler, label encoder,
    feature selector, and Voting Ensemble model once at construction time,
    then serves repeated predict() calls efficiently (used by the Streamlit
    dashboard to avoid re-loading multi-megabyte model files on every
    user interaction).
    """

    def __init__(
        self,
        model_path: str = VOTING_MODEL_PATH,
        scaler_path: str = SCALER_PATH,
        label_encoder_path: str = LABEL_ENCODER_PATH,
        selector_path: str = FEATURE_SELECTOR_PATH,
        features_path: str = SELECTED_FEATURES_PATH,
    ):
        self._assert_artifacts_exist(
            model_path, scaler_path, label_encoder_path, selector_path, features_path
        )

        logger.info("Loading trained artifacts for inference...")
        self.preprocessor = DataPreprocessor.load_artifacts(scaler_path, label_encoder_path)
        self.feature_selector = FeatureSelector.load(selector_path, features_path)
        self.model = load_voting_ensemble(model_path)
        self.class_names: list[str] = list(self.preprocessor.label_encoder.classes_)
        logger.info(
            "ThreatPredictor ready. Classes=%s, selected_features=%d",
            self.class_names,
            len(self.feature_selector.selected_features_),
        )

    @staticmethod
    def _assert_artifacts_exist(*paths: str) -> None:
        missing = [str(p) for p in paths if not __import__("os").path.exists(p)]
        if missing:
            raise ArtifactNotFoundError(
                "The following required model artifacts were not found: "
                f"{missing}. Run the training pipeline first: "
                "`python -m src.pipeline`."
            )

    # ------------------------------------------------------------------ #
    # Input alignment
    # ------------------------------------------------------------------ #
    def _align_input_schema(self, df: pd.DataFrame) -> pd.DataFrame:
        """Ensure the uploaded dataframe has every raw CICIDS-2017 feature
        column the scaler was fit on, filling any absent columns with zero
        and warning the caller (keeps the dashboard usable with partial
        real-world exports that may omit a handful of rarely populated
        columns)."""
        df = df.copy()
        missing = [c for c in CICIDS_FEATURE_COLUMNS if c not in df.columns]
        if missing:
            logger.warning(
                "Uploaded data is missing %d expected column(s); filling with 0: %s",
                len(missing),
                missing[:10],
            )
            for col in missing:
                df[col] = 0.0

        extra = [c for c in df.columns if c not in CICIDS_FEATURE_COLUMNS and c != "Label"]
        if extra:
            logger.info("Ignoring %d unrecognised column(s) in uploaded data.", len(extra))

        return df[CICIDS_FEATURE_COLUMNS]

    # ------------------------------------------------------------------ #
    # Prediction
    # ------------------------------------------------------------------ #
    def predict(self, df: pd.DataFrame) -> PredictionBatch:
        """
        Run the full inference pipeline on a raw (unscaled) dataframe:
        clean -> scale -> select features -> predict -> decode labels.
        """
        start = time.time()
        try:
            aligned = self._align_input_schema(df)
            cleaned = self.preprocessor.clean(aligned, preserve_row_count=True)

            scaled = self.preprocessor.transform_features(cleaned[CICIDS_FEATURE_COLUMNS])
            selected = self.feature_selector.transform(scaled)

            proba = self.model.predict_proba(selected)
            pred_indices = np.argmax(proba, axis=1)
            confidence = proba[np.arange(len(proba)), pred_indices]

            predicted_labels = self.preprocessor.inverse_transform_labels(pred_indices)

            proba_df = pd.DataFrame(proba, columns=self.class_names, index=selected.index)

            elapsed = time.time() - start
            logger.info(
                "Inference complete: %d flows classified in %.4f seconds (%.2f flows/sec)",
                len(df),
                elapsed,
                len(df) / elapsed if elapsed > 0 else float("inf"),
            )

            return PredictionBatch(
                predictions=list(predicted_labels),
                confidence=[float(c) for c in confidence],
                class_probabilities=proba_df,
                selected_features=selected,
                inference_time_seconds=elapsed,
            )
        except Exception as exc:  # noqa: BLE001
            raise InferenceError(f"Prediction failed: {exc}") from exc

    def predict_single(self, row: dict) -> dict:
        """Convenience wrapper for classifying a single flow, e.g. from a
        manual-entry form in the dashboard."""
        df = pd.DataFrame([row])
        batch = self.predict(df)
        return {
            "prediction": batch.predictions[0],
            "confidence": batch.confidence[0],
            "probabilities": batch.class_probabilities.iloc[0].to_dict(),
        }
