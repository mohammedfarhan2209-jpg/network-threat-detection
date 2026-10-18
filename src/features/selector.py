"""
selector.py
===========
Module 2: Feature Engineering and Dimensionality Reduction (Slide 18).

Reduces the 78 raw CICFlowMeter statistical features down to the top-K
(default 30, per Slide 6 / Slide 12) most informative features using
`SelectKBest`, which both speeds up CPU-only training/inference (Slide 6,
Objective 4: "sub-second inference latency ... without GPU requirements")
and improves interpretability of the downstream SHAP explanations.
"""

from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_selection import (
    SelectKBest,
    f_classif,
    mutual_info_classif,
)

from src.config import (
    FEATURE_SELECTOR_PATH,
    SELECTED_FEATURES_PATH,
    feature_selection_config,
)
from src.exceptions import FeatureSelectionError
from src.logger import get_logger

logger = get_logger(__name__)

_SCORING_FUNCTIONS = {
    "f_classif": f_classif,
    "mutual_info_classif": mutual_info_classif,
}


class FeatureSelector:
    """Wraps `sklearn.feature_selection.SelectKBest` with persistence and
    convenience helpers for retrieving human-readable selected feature names
    and their importance scores (used by the dashboard's feature-importance
    chart)."""

    def __init__(self, config=feature_selection_config):
        if config.method not in _SCORING_FUNCTIONS:
            raise FeatureSelectionError(
                f"Unsupported feature selection method '{config.method}'. "
                f"Choose one of {list(_SCORING_FUNCTIONS)}."
            )
        self.config = config
        self.selector = SelectKBest(
            score_func=_SCORING_FUNCTIONS[config.method],
            k=min(config.top_k, 1),  # placeholder; corrected in fit() once we know n_features
        )
        self.selected_features_: list[str] = []
        self.scores_: dict[str, float] = {}
        self._is_fitted = False

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "FeatureSelector":
        try:
            k = min(self.config.top_k, X.shape[1])
            self.selector = SelectKBest(score_func=_SCORING_FUNCTIONS[self.config.method], k=k)
            self.selector.fit(X, y)

            mask = self.selector.get_support()
            self.selected_features_ = list(X.columns[mask])

            raw_scores = self.selector.scores_
            self.scores_ = {
                col: (float(score) if not np.isnan(score) else 0.0)
                for col, score in zip(X.columns, raw_scores)
            }
            self._is_fitted = True

            logger.info(
                "Feature selection complete: reduced %d -> %d features using '%s'",
                X.shape[1],
                len(self.selected_features_),
                self.config.method,
            )
            return self
        except Exception as exc:  # noqa: BLE001
            raise FeatureSelectionError(f"Feature selection fitting failed: {exc}") from exc

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not self._is_fitted:
            raise FeatureSelectionError("FeatureSelector must be fit before calling transform().")
        missing = [c for c in self.selected_features_ if c not in X.columns]
        if missing:
            raise FeatureSelectionError(
                f"Input dataframe is missing {len(missing)} required feature(s): {missing[:5]}..."
            )
        return X[self.selected_features_].copy()

    def fit_transform(self, X: pd.DataFrame, y: np.ndarray) -> pd.DataFrame:
        return self.fit(X, y).transform(X)

    def top_features_ranked(self, n: int | None = None) -> list[tuple[str, float]]:
        """Return `(feature_name, score)` pairs sorted by descending score,
        restricted to the selected feature subset."""
        ranked = sorted(
            ((f, self.scores_.get(f, 0.0)) for f in self.selected_features_),
            key=lambda pair: pair[1],
            reverse=True,
        )
        return ranked[:n] if n else ranked

    # ------------------------------------------------------------------ #
    # Persistence
    # ------------------------------------------------------------------ #
    def save(
        self,
        selector_path: str = FEATURE_SELECTOR_PATH,
        features_path: str = SELECTED_FEATURES_PATH,
    ) -> None:
        if not self._is_fitted:
            raise FeatureSelectionError("Cannot save a FeatureSelector that has not been fit.")
        joblib.dump(self.selector, selector_path)
        with open(features_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "selected_features": self.selected_features_,
                    "scores": self.scores_,
                    "method": self.config.method,
                    "top_k": self.config.top_k,
                },
                f,
                indent=2,
            )
        logger.info("Saved feature selector -> %s, feature list -> %s", selector_path, features_path)

    @classmethod
    def load(
        cls,
        selector_path: str = FEATURE_SELECTOR_PATH,
        features_path: str = SELECTED_FEATURES_PATH,
        config=feature_selection_config,
    ) -> "FeatureSelector":
        instance = cls(config=config)
        instance.selector = joblib.load(selector_path)
        with open(features_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        instance.selected_features_ = payload["selected_features"]
        instance.scores_ = payload["scores"]
        instance._is_fitted = True
        logger.info("Loaded feature selector with %d selected features", len(instance.selected_features_))
        return instance
