"""
shap_explainer.py
==================
Module 5: Explainable AI (XAI) Mapping (Slide 18).

Computes SHAP (SHapley Additive exPlanations) values to explain *why* the
model flagged a given network flow as a particular threat category
(Slide 5: "Explainable AI (SHAP) provides transparent justification for
every threat flagged by the model"; Slide 7, Objective 5).

Design decision
----------------
`shap.TreeExplainer` provides exact, fast Shapley values for individual tree
ensembles (Random Forest, XGBoost) but does not have a closed-form
implementation for an arbitrary `VotingClassifier` wrapping two different
model families. Rather than falling back to the much slower model-agnostic
`KernelExplainer` for the combined ensemble (which the literature review
itself flags as a weakness — Slide 9: "SHAP slows real-time processing"),
this module explains predictions using the trained **XGBoost** base learner,
which is itself one half of the Voting Ensemble and is fit on the exact same
preprocessed, feature-selected inputs. This keeps explanations both fast and
exact, while remaining fully representative of the feature signal the
ensemble votes on.

Per Slide 19's documented solution to the "SHAP was slow on large data"
challenge, this module computes SHAP values once per session and caches the
`Explainer` object (tree traversal setup is the expensive part, not
individual value computation).
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import SHAP_SUMMARY_FIG
from src.exceptions import ExplainabilityError
from src.logger import get_logger

logger = get_logger(__name__)


class ThreatExplainer:
    """SHAP-based explainability wrapper around a fitted tree-ensemble
    classifier (Random Forest or XGBoost)."""

    def __init__(self, model: Any, feature_names: list[str], class_names: list[str]):
        try:
            import shap
        except ImportError as exc:
            raise ExplainabilityError(
                "shap is not installed. Run `pip install shap` to enable "
                "explainable-AI features."
            ) from exc

        self._shap = shap
        self.model = model
        self.feature_names = feature_names
        self.class_names = class_names
        self._explainer = None  # lazily built, then cached for the session

    # ------------------------------------------------------------------ #
    # Explainer construction (cached)
    # ------------------------------------------------------------------ #
    def _get_explainer(self):
        if self._explainer is None:
            logger.info("Building SHAP TreeExplainer (one-time cost per session)...")
            self._explainer = self._shap.TreeExplainer(self.model)
        return self._explainer

    # ------------------------------------------------------------------ #
    # Value computation
    # ------------------------------------------------------------------ #
    def compute_shap_values(self, X: pd.DataFrame):
        """
        Compute SHAP values for every row in `X`.

        Returns a `shap.Explanation` object (SHAP >= 0.40 unified API) with
        shape (n_samples, n_features, n_classes) for multi-class models.
        """
        try:
            explainer = self._get_explainer()
            explanation = explainer(X)
            return explanation
        except Exception as exc:  # noqa: BLE001
            raise ExplainabilityError(f"SHAP value computation failed: {exc}") from exc

    def explain_instance(
        self, x_row: pd.DataFrame, predicted_class_idx: int, top_n: int = 10
    ) -> list[dict[str, Any]]:
        """
        Explain a single prediction, returning the top-N contributing
        features ranked by absolute SHAP value for the predicted class.
        Powers the dashboard's per-alert "Why was this flagged?" panel.
        """
        try:
            explanation = self.compute_shap_values(x_row)
            values = np.asarray(explanation.values)

            # Normalise shape across binary vs multi-class / SHAP versions:
            # expected shapes: (n_samples, n_features, n_classes) or
            # (n_samples, n_features) for binary/single-output models.
            if values.ndim == 3:
                row_values = values[0, :, predicted_class_idx]
            else:
                row_values = values[0, :]

            contributions = list(zip(self.feature_names, row_values, x_row.iloc[0].values))
            contributions.sort(key=lambda item: abs(item[1]), reverse=True)

            return [
                {
                    "feature": feat,
                    "shap_value": float(val),
                    "feature_value": float(raw_val),
                    "direction": "increases risk" if val > 0 else "decreases risk",
                }
                for feat, val, raw_val in contributions[:top_n]
            ]
        except Exception as exc:  # noqa: BLE001
            raise ExplainabilityError(f"Failed to explain instance: {exc}") from exc

    # ------------------------------------------------------------------ #
    # Visualisation
    # ------------------------------------------------------------------ #
    def plot_summary(
        self, X_sample: pd.DataFrame, output_path: str = SHAP_SUMMARY_FIG, max_display: int = 15
    ) -> str:
        """Save a global SHAP summary (beeswarm) plot showing overall
        feature importance across a representative sample of flows."""
        try:
            explanation = self.compute_shap_values(X_sample)
            values = np.asarray(explanation.values)

            fig = plt.figure(figsize=(10, 8))
            if values.ndim == 3:
                # Multi-class: average |SHAP| across classes for a global view.
                mean_abs = np.abs(values).mean(axis=2)
                self._shap.summary_plot(
                    mean_abs,
                    X_sample,
                    feature_names=self.feature_names,
                    max_display=max_display,
                    show=False,
                )
            else:
                self._shap.summary_plot(
                    values,
                    X_sample,
                    feature_names=self.feature_names,
                    max_display=max_display,
                    show=False,
                )
            plt.tight_layout()
            fig.savefig(output_path, dpi=150, bbox_inches="tight")
            plt.close(fig)
            logger.info("SHAP summary plot saved to %s", output_path)
            return str(output_path)
        except Exception as exc:  # noqa: BLE001
            raise ExplainabilityError(f"Failed to generate SHAP summary plot: {exc}") from exc

    def feature_importance_bar_data(self, X_sample: pd.DataFrame) -> pd.DataFrame:
        """Return a tidy dataframe of mean |SHAP value| per feature, sorted
        descending — used to render the dashboard's bar chart natively in
        Streamlit (avoids matplotlib rendering inside the web app)."""
        try:
            explanation = self.compute_shap_values(X_sample)
            values = np.asarray(explanation.values)
            if values.ndim == 3:
                mean_abs = np.abs(values).mean(axis=(0, 2))
            else:
                mean_abs = np.abs(values).mean(axis=0)

            df = pd.DataFrame(
                {"feature": self.feature_names, "mean_abs_shap": mean_abs}
            ).sort_values("mean_abs_shap", ascending=False, ignore_index=True)
            return df
        except Exception as exc:  # noqa: BLE001
            raise ExplainabilityError(f"Failed to compute feature importance data: {exc}") from exc
