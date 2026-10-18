"""
evaluate.py
===========
Model evaluation utilities producing every metric requested in the project
brief: Accuracy, Precision, Recall, F1-score, ROC-AUC, and a Confusion
Matrix, plus supporting visualisations saved under `reports/figures/`.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any

import matplotlib

matplotlib.use("Agg")  # headless rendering (safe for servers / CI)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import label_binarize

from src.config import CONFUSION_MATRIX_FIG, METRICS_PATH, ROC_CURVE_FIG
from src.exceptions import ModelEvaluationError
from src.logger import get_logger

logger = get_logger(__name__)


@dataclass
class EvaluationResult:
    """All computed evaluation metrics for a single model."""

    model_name: str
    accuracy: float
    precision_macro: float
    recall_macro: float
    f1_macro: float
    precision_weighted: float
    recall_weighted: float
    f1_weighted: float
    roc_auc_macro: float | None
    confusion_matrix: list[list[int]]
    classification_report: dict[str, Any]
    class_names: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluate_model(
    model,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    class_names: list[str],
    model_name: str = "model",
) -> EvaluationResult:
    """
    Compute the full evaluation suite for a fitted classifier on held-out
    test data.
    """
    try:
        y_pred = model.predict(X_test)

        accuracy = accuracy_score(y_test, y_pred)
        precision_macro = precision_score(y_test, y_pred, average="macro", zero_division=0)
        recall_macro = recall_score(y_test, y_pred, average="macro", zero_division=0)
        f1_macro = f1_score(y_test, y_pred, average="macro", zero_division=0)
        precision_weighted = precision_score(y_test, y_pred, average="weighted", zero_division=0)
        recall_weighted = recall_score(y_test, y_pred, average="weighted", zero_division=0)
        f1_weighted = f1_score(y_test, y_pred, average="weighted", zero_division=0)

        roc_auc: float | None
        try:
            if hasattr(model, "predict_proba"):
                y_proba = model.predict_proba(X_test)
                labels = list(range(len(class_names)))
                y_test_bin = label_binarize(y_test, classes=labels)
                if y_test_bin.shape[1] == 1:  # binary edge case
                    roc_auc = roc_auc_score(y_test, y_proba[:, 1])
                else:
                    roc_auc = roc_auc_score(
                        y_test_bin, y_proba, average="macro", multi_class="ovr"
                    )
            else:
                roc_auc = None
        except Exception as roc_exc:  # noqa: BLE001
            logger.warning("ROC-AUC computation skipped: %s", roc_exc)
            roc_auc = None

        cm = confusion_matrix(y_test, y_pred, labels=list(range(len(class_names))))
        report = classification_report(
            y_test,
            y_pred,
            labels=list(range(len(class_names))),
            target_names=class_names,
            output_dict=True,
            zero_division=0,
        )

        result = EvaluationResult(
            model_name=model_name,
            accuracy=float(accuracy),
            precision_macro=float(precision_macro),
            recall_macro=float(recall_macro),
            f1_macro=float(f1_macro),
            precision_weighted=float(precision_weighted),
            recall_weighted=float(recall_weighted),
            f1_weighted=float(f1_weighted),
            roc_auc_macro=float(roc_auc) if roc_auc is not None else None,
            confusion_matrix=cm.tolist(),
            classification_report=report,
            class_names=class_names,
        )

        logger.info(
            "[%s] accuracy=%.4f | precision(macro)=%.4f | recall(macro)=%.4f | "
            "f1(macro)=%.4f | roc_auc(macro)=%s",
            model_name,
            result.accuracy,
            result.precision_macro,
            result.recall_macro,
            result.f1_macro,
            f"{result.roc_auc_macro:.4f}" if result.roc_auc_macro is not None else "N/A",
        )
        return result
    except Exception as exc:  # noqa: BLE001
        raise ModelEvaluationError(f"Evaluation failed for model '{model_name}': {exc}") from exc


def plot_confusion_matrix(
    result: EvaluationResult, output_path: str = CONFUSION_MATRIX_FIG
) -> str:
    """Render and save a heatmap of the confusion matrix."""
    try:
        cm = np.array(result.confusion_matrix)
        cm_normalized = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-9)

        fig, ax = plt.subplots(figsize=(9, 7))
        sns.heatmap(
            cm_normalized,
            annot=cm,
            fmt="d",
            cmap="Blues",
            xticklabels=result.class_names,
            yticklabels=result.class_names,
            cbar_kws={"label": "Proportion of true class"},
            ax=ax,
        )
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")
        ax.set_title(f"Confusion Matrix — {result.model_name}")
        plt.xticks(rotation=45, ha="right")
        plt.yticks(rotation=0)
        plt.tight_layout()
        fig.savefig(output_path, dpi=150)
        plt.close(fig)
        logger.info("Confusion matrix saved to %s", output_path)
        return str(output_path)
    except Exception as exc:  # noqa: BLE001
        raise ModelEvaluationError(f"Failed to plot confusion matrix: {exc}") from exc


def plot_roc_curves(
    model,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    class_names: list[str],
    output_path: str = ROC_CURVE_FIG,
) -> str | None:
    """Plot one-vs-rest ROC curves for every class."""
    from sklearn.metrics import RocCurveDisplay

    if not hasattr(model, "predict_proba"):
        logger.warning("Model has no predict_proba; skipping ROC curve plot.")
        return None

    try:
        y_proba = model.predict_proba(X_test)
        labels = list(range(len(class_names)))
        y_test_bin = label_binarize(y_test, classes=labels)

        fig, ax = plt.subplots(figsize=(9, 7))
        for i, class_name in enumerate(class_names):
            if y_test_bin.shape[1] == 1:
                continue
            RocCurveDisplay.from_predictions(
                y_test_bin[:, i], y_proba[:, i], name=class_name, ax=ax
            )
        ax.plot([0, 1], [0, 1], linestyle="--", color="grey", label="Chance")
        ax.set_title("ROC Curves (One-vs-Rest) by Threat Category")
        ax.legend(loc="lower right", fontsize=8)
        plt.tight_layout()
        fig.savefig(output_path, dpi=150)
        plt.close(fig)
        logger.info("ROC curves saved to %s", output_path)
        return str(output_path)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Failed to plot ROC curves: %s", exc)
        return None


def save_metrics(results: dict[str, EvaluationResult], output_path: str = METRICS_PATH) -> None:
    """Persist all evaluation results (one per model) as JSON for the
    Streamlit dashboard's "Model Performance" tab."""
    try:
        payload = {name: result.to_dict() for name, result in results.items()}
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        logger.info("Metrics report saved to %s", output_path)
    except Exception as exc:  # noqa: BLE001
        raise ModelEvaluationError(f"Failed to save metrics report: {exc}") from exc


def load_metrics(input_path: str = METRICS_PATH) -> dict[str, Any]:
    with open(input_path, "r", encoding="utf-8") as f:
        return json.load(f)
