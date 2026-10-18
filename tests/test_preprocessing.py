"""Unit tests for src.preprocessing.preprocess."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import PreprocessingConfig
from src.exceptions import PreprocessingError
from src.preprocessing.preprocess import DataPreprocessor


def test_clean_removes_infinite_and_missing_values(synthetic_df):
    config = PreprocessingConfig(apply_smote=False)
    preprocessor = DataPreprocessor(config=config)
    cleaned = preprocessor.clean(synthetic_df)

    feature_cols = [c for c in cleaned.columns if c != "Label"]
    assert not np.isinf(cleaned[feature_cols].to_numpy(dtype=float)).any()
    assert cleaned[feature_cols].isna().sum().sum() == 0


def test_clean_preserve_row_count_never_drops_rows(synthetic_df):
    config = PreprocessingConfig(apply_smote=False, missing_value_strategy="drop")
    preprocessor = DataPreprocessor(config=config)
    original_len = len(synthetic_df)
    cleaned = preprocessor.clean(synthetic_df, preserve_row_count=True)
    assert len(cleaned) == original_len


def test_run_produces_correctly_shaped_splits(small_synthetic_df):
    config = PreprocessingConfig(apply_smote=False, test_size=0.2, validation_size=0.1)
    preprocessor = DataPreprocessor(config=config)
    split = preprocessor.run(small_synthetic_df)

    total_input_rows = len(small_synthetic_df)
    # Allow for duplicate-row dropping during cleaning.
    assert len(split.X_train) + len(split.X_val) + len(split.X_test) <= total_input_rows
    assert len(split.X_train) == len(split.y_train)
    assert len(split.X_val) == len(split.y_val)
    assert len(split.X_test) == len(split.y_test)
    assert set(split.class_names) == set(small_synthetic_df["Label"].unique())


def test_scaled_features_are_within_unit_range(small_synthetic_df):
    config = PreprocessingConfig(apply_smote=False)
    preprocessor = DataPreprocessor(config=config)
    split = preprocessor.run(small_synthetic_df)

    assert split.X_train.min().min() >= -1e-9
    assert split.X_train.max().max() <= 1.0 + 1e-9


def test_missing_target_column_raises(small_synthetic_df):
    preprocessor = DataPreprocessor(config=PreprocessingConfig(apply_smote=False))
    with pytest.raises(PreprocessingError):
        preprocessor.run(small_synthetic_df, target_column="NonExistentColumn")


def test_transform_before_fit_raises():
    preprocessor = DataPreprocessor(config=PreprocessingConfig(apply_smote=False))
    dummy = pd.DataFrame({"a": [1.0, 2.0]})
    with pytest.raises(PreprocessingError):
        preprocessor.transform_features(dummy)


def test_label_round_trip(small_synthetic_df):
    preprocessor = DataPreprocessor(config=PreprocessingConfig(apply_smote=False))
    y_encoded = preprocessor.fit_transform_labels(small_synthetic_df["Label"])
    y_decoded = preprocessor.inverse_transform_labels(y_encoded)
    assert list(y_decoded) == list(small_synthetic_df["Label"])
