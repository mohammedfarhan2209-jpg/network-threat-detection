"""
preprocess.py
=============
Module 1: Data Ingestion and Preprocessing (per project Slide 18).

Implements the full cleaning -> encoding -> scaling -> balancing pipeline
described in the project's "Proposed Method" (Slide 12) and "Architecture"
(Slide 15):

    1. Remove NaN / infinite values.
    2. Encode the target label with `LabelEncoder`.
    3. Scale all numeric features to [0, 1] with `MinMaxScaler`.
    4. Balance rare attack classes with SMOTE so the model does not simply
       collapse to predicting the majority ("Normal") class.

All fitted transformers (scaler, label encoder) are persisted with `joblib`
so that the exact same transformation can be replayed at inference time in
the Streamlit dashboard.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, MinMaxScaler

from src.config import (
    LABEL_ENCODER_PATH,
    SCALER_PATH,
    TARGET_COLUMN,
    preprocessing_config,
)
from src.data.schema import CICIDS_FEATURE_COLUMNS
from src.exceptions import PreprocessingError
from src.logger import get_logger

logger = get_logger(__name__)


@dataclass
class SplitData:
    """Container for the outputs of the preprocessing pipeline."""

    X_train: pd.DataFrame
    X_val: pd.DataFrame
    X_test: pd.DataFrame
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray
    feature_columns: list[str]
    class_names: list[str]


class DataPreprocessor:
    """
    Encapsulates the full cleaning -> encoding -> scaling -> balancing
    pipeline used to transform raw CICIDS-2017 flow records into
    model-ready tensors.
    """

    def __init__(self, config=preprocessing_config):
        self.config = config
        self.scaler: MinMaxScaler = MinMaxScaler()
        self.label_encoder: LabelEncoder = LabelEncoder()
        self._is_fitted: bool = False

    # ------------------------------------------------------------------ #
    # Cleaning
    # ------------------------------------------------------------------ #
    def clean(self, df: pd.DataFrame, preserve_row_count: bool = False) -> pd.DataFrame:
        """Remove duplicate rows, coerce infinities to NaN, and impute
        remaining missing values in numeric feature columns.

        Parameters
        ----------
        preserve_row_count:
            When True (used during inference on user-uploaded data), rows are
            never dropped — duplicates are kept and missing values are always
            imputed rather than removed — so the number of predictions
            returned always matches the number of uploaded rows 1:1.
        """
        try:
            df = df.copy()

            if self.config.drop_duplicate_rows and not preserve_row_count:
                before = len(df)
                df = df.drop_duplicates()
                logger.info("Dropped %d duplicate rows", before - len(df))

            available_features = [c for c in CICIDS_FEATURE_COLUMNS if c in df.columns]
            if not available_features:
                raise PreprocessingError(
                    "None of the expected CICIDS-2017 feature columns were found "
                    "in the input dataframe."
                )

            # Coerce non-numeric junk (e.g. stray strings) to NaN, then handle
            # +/- infinity, which commonly appears in 'Flow Bytes/s' and
            # 'Flow Packets/s' when Flow Duration is zero.
            for col in available_features:
                df[col] = pd.to_numeric(df[col], errors="coerce")

            if self.config.clip_infinite_values:
                n_inf = np.isinf(df[available_features].to_numpy()).sum()
                df[available_features] = df[available_features].replace(
                    [np.inf, -np.inf], np.nan
                )
                logger.info("Replaced %d infinite values with NaN", int(n_inf))

            n_missing_before = df[available_features].isna().sum().sum()
            if self.config.missing_value_strategy == "drop" and not preserve_row_count:
                df = df.dropna(subset=available_features)
            else:
                agg = "median" if self.config.missing_value_strategy == "median" else "mean"
                fill_values = getattr(df[available_features], agg)()
                df[available_features] = df[available_features].fillna(fill_values)
                # Any column that was entirely NaN (agg itself is NaN) falls back to 0.
                df[available_features] = df[available_features].fillna(0.0)

            logger.info(
                "Imputed %d missing values using strategy='%s'",
                int(n_missing_before),
                self.config.missing_value_strategy,
            )

            return df.reset_index(drop=True)
        except PreprocessingError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise PreprocessingError(f"Data cleaning failed: {exc}") from exc

    # ------------------------------------------------------------------ #
    # Encoding + scaling (fit on training data only)
    # ------------------------------------------------------------------ #
    def fit_transform_features(self, X: pd.DataFrame) -> pd.DataFrame:
        """Fit the MinMaxScaler on `X` and return the scaled dataframe."""
        try:
            scaled = self.scaler.fit_transform(X.to_numpy(dtype=float))
            self._is_fitted = True
            return pd.DataFrame(scaled, columns=X.columns, index=X.index)
        except Exception as exc:  # noqa: BLE001
            raise PreprocessingError(f"Feature scaling (fit_transform) failed: {exc}") from exc

    def transform_features(self, X: pd.DataFrame) -> pd.DataFrame:
        """Apply an already-fitted MinMaxScaler to new data (e.g. at inference)."""
        if not self._is_fitted:
            raise PreprocessingError(
                "Scaler has not been fitted yet. Call fit_transform_features first, "
                "or load a previously fitted scaler via load_artifacts()."
            )
        try:
            scaled = self.scaler.transform(X.to_numpy(dtype=float))
            return pd.DataFrame(scaled, columns=X.columns, index=X.index)
        except Exception as exc:  # noqa: BLE001
            raise PreprocessingError(f"Feature scaling (transform) failed: {exc}") from exc

    def fit_transform_labels(self, y: pd.Series) -> np.ndarray:
        try:
            return self.label_encoder.fit_transform(y)
        except Exception as exc:  # noqa: BLE001
            raise PreprocessingError(f"Label encoding (fit_transform) failed: {exc}") from exc

    def transform_labels(self, y: pd.Series) -> np.ndarray:
        try:
            return self.label_encoder.transform(y)
        except Exception as exc:  # noqa: BLE001
            raise PreprocessingError(f"Label encoding (transform) failed: {exc}") from exc

    def inverse_transform_labels(self, y_encoded: np.ndarray) -> np.ndarray:
        return self.label_encoder.inverse_transform(y_encoded)

    # ------------------------------------------------------------------ #
    # Balancing
    # ------------------------------------------------------------------ #
    def balance_with_smote(self, X: pd.DataFrame, y: np.ndarray) -> tuple[pd.DataFrame, np.ndarray]:
        """
        Apply SMOTE (Synthetic Minority Over-sampling Technique) to synthesize
        additional samples of rare attack classes (Slide 15: "Balancing:
        SMOTE creates extra samples of rare attack types so the model
        learns them properly").
        """
        if not self.config.apply_smote:
            return X, y
        try:
            from imblearn.over_sampling import SMOTE
        except ImportError as exc:
            raise PreprocessingError(
                "imbalanced-learn is not installed. Run `pip install imbalanced-learn` "
                "or set preprocessing_config.apply_smote = False."
            ) from exc

        try:
            # SMOTE requires k_neighbors < size of the smallest class.
            class_counts = pd.Series(y).value_counts()
            safe_k = min(self.config.smote_k_neighbors, max(1, class_counts.min() - 1))
            if safe_k < 1:
                logger.warning(
                    "Smallest class has only %d sample(s); skipping SMOTE.",
                    int(class_counts.min()),
                )
                return X, y

            smote = SMOTE(
                sampling_strategy=self.config.smote_sampling_strategy,
                k_neighbors=safe_k,
                random_state=self.config.random_state,
            )
            X_res, y_res = smote.fit_resample(X, y)
            logger.info(
                "SMOTE balancing complete: %d -> %d samples (k_neighbors=%d)",
                len(X),
                len(X_res),
                safe_k,
            )
            return pd.DataFrame(X_res, columns=X.columns), np.asarray(y_res)
        except Exception as exc:  # noqa: BLE001
            raise PreprocessingError(f"SMOTE balancing failed: {exc}") from exc

    # ------------------------------------------------------------------ #
    # Orchestration
    # ------------------------------------------------------------------ #
    def run(self, df: pd.DataFrame, target_column: str = TARGET_COLUMN) -> SplitData:
        """
        Execute the complete preprocessing pipeline end-to-end:
        clean -> split -> scale -> balance (train split only).

        SMOTE and scaling are fitted exclusively on the training split to
        avoid data leakage into validation/test metrics.
        """
        logger.info("Starting preprocessing pipeline on %d raw rows", len(df))
        df = self.clean(df)

        if target_column not in df.columns:
            raise PreprocessingError(f"Target column '{target_column}' not present in dataframe.")

        feature_columns = [c for c in CICIDS_FEATURE_COLUMNS if c in df.columns]
        X = df[feature_columns]
        y_raw = df[target_column]

        y_encoded = self.fit_transform_labels(y_raw)
        class_names = list(self.label_encoder.classes_)

        # Stratified split: train / temp -> temp splits into val / test.
        X_train, X_temp, y_train, y_temp = train_test_split(
            X,
            y_encoded,
            test_size=(self.config.test_size + self.config.validation_size),
            stratify=y_encoded,
            random_state=self.config.random_state,
        )
        relative_test_size = self.config.test_size / (
            self.config.test_size + self.config.validation_size
        )
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp,
            y_temp,
            test_size=relative_test_size,
            stratify=y_temp,
            random_state=self.config.random_state,
        )

        # Fit scaler on training data only, then apply to val/test.
        X_train_scaled = self.fit_transform_features(X_train)
        X_val_scaled = self.transform_features(X_val)
        X_test_scaled = self.transform_features(X_test)

        # Balance only the training split.
        X_train_balanced, y_train_balanced = self.balance_with_smote(X_train_scaled, y_train)

        logger.info(
            "Preprocessing complete: train=%d, val=%d, test=%d, features=%d, classes=%d",
            len(X_train_balanced),
            len(X_val_scaled),
            len(X_test_scaled),
            len(feature_columns),
            len(class_names),
        )

        return SplitData(
            X_train=X_train_balanced,
            X_val=X_val_scaled,
            X_test=X_test_scaled,
            y_train=y_train_balanced,
            y_val=y_val,
            y_test=y_test,
            feature_columns=feature_columns,
            class_names=class_names,
        )

    # ------------------------------------------------------------------ #
    # Persistence
    # ------------------------------------------------------------------ #
    def save_artifacts(
        self, scaler_path: str = SCALER_PATH, label_encoder_path: str = LABEL_ENCODER_PATH
    ) -> None:
        joblib.dump(self.scaler, scaler_path)
        joblib.dump(self.label_encoder, label_encoder_path)
        logger.info("Saved scaler -> %s, label encoder -> %s", scaler_path, label_encoder_path)

    @classmethod
    def load_artifacts(
        cls,
        scaler_path: str = SCALER_PATH,
        label_encoder_path: str = LABEL_ENCODER_PATH,
        config=preprocessing_config,
    ) -> "DataPreprocessor":
        instance = cls(config=config)
        instance.scaler = joblib.load(scaler_path)
        instance.label_encoder = joblib.load(label_encoder_path)
        instance._is_fitted = True
        logger.info("Loaded preprocessing artifacts from %s and %s", scaler_path, label_encoder_path)
        return instance
