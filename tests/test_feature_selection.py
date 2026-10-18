"""Unit tests for src.features.selector."""

from __future__ import annotations

import pytest

from src.config import FeatureSelectionConfig, PreprocessingConfig
from src.exceptions import FeatureSelectionError
from src.features.selector import FeatureSelector
from src.preprocessing.preprocess import DataPreprocessor


@pytest.fixture()
def prepared_split(small_synthetic_df):
    preprocessor = DataPreprocessor(config=PreprocessingConfig(apply_smote=False))
    return preprocessor.run(small_synthetic_df)


def test_fit_transform_reduces_dimensionality(prepared_split):
    selector = FeatureSelector(config=FeatureSelectionConfig(top_k=15))
    X_selected = selector.fit_transform(prepared_split.X_train, prepared_split.y_train)

    assert X_selected.shape[1] == 15
    assert len(selector.selected_features_) == 15
    assert set(X_selected.columns) == set(selector.selected_features_)


def test_transform_without_fit_raises(prepared_split):
    selector = FeatureSelector(config=FeatureSelectionConfig(top_k=15))
    with pytest.raises(FeatureSelectionError):
        selector.transform(prepared_split.X_test)


def test_top_k_larger_than_available_features_is_capped(prepared_split):
    n_available = prepared_split.X_train.shape[1]
    selector = FeatureSelector(config=FeatureSelectionConfig(top_k=n_available + 50))
    X_selected = selector.fit_transform(prepared_split.X_train, prepared_split.y_train)
    assert X_selected.shape[1] == n_available


def test_top_features_ranked_returns_sorted_scores(prepared_split):
    selector = FeatureSelector(config=FeatureSelectionConfig(top_k=10))
    selector.fit(prepared_split.X_train, prepared_split.y_train)
    ranked = selector.top_features_ranked()
    scores = [score for _, score in ranked]
    assert scores == sorted(scores, reverse=True)


def test_save_and_load_round_trip(prepared_split, tmp_path):
    selector = FeatureSelector(config=FeatureSelectionConfig(top_k=12))
    selector.fit(prepared_split.X_train, prepared_split.y_train)

    selector_path = tmp_path / "selector.pkl"
    features_path = tmp_path / "features.json"
    selector.save(selector_path=str(selector_path), features_path=str(features_path))

    loaded = FeatureSelector.load(
        selector_path=str(selector_path), features_path=str(features_path)
    )
    assert loaded.selected_features_ == selector.selected_features_
    pd_transformed = loaded.transform(prepared_split.X_test)
    assert list(pd_transformed.columns) == loaded.selected_features_
