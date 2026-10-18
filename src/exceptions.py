"""
exceptions.py
=============
Custom exception hierarchy for the Network Traffic Threat Detection system.

Every exception captures the originating file name and line number of the
error (in the spirit of production-grade Python error handling) so that
failures surfaced in logs, the Streamlit dashboard, or CI pipelines are easy
to trace back to their root cause.
"""

from __future__ import annotations

import sys
from types import TracebackType
from typing import Optional


def _build_error_message(error: Exception, error_detail: "sys") -> str:
    """
    Construct a detailed, human-readable error message including the
    file name and line number where the exception originated.
    """
    exc_type, exc_value, exc_tb = error_detail.exc_info()
    if exc_tb is None:
        return f"Error: {error}"

    tb: TracebackType = exc_tb
    # Walk to the last frame so nested calls point at the true origin.
    while tb.tb_next is not None:
        tb = tb.tb_next

    file_name = tb.tb_frame.f_code.co_filename
    line_number = tb.tb_lineno
    return (
        f"Error occurred in script [{file_name}] "
        f"at line [{line_number}]: {error}"
    )


class NetworkThreatDetectionError(Exception):
    """Base exception for all custom errors raised by this project."""

    def __init__(self, error_message: str, error_detail: Optional["sys"] = None):
        if error_detail is not None:
            self.error_message = _build_error_message(
                Exception(error_message), error_detail
            )
        else:
            self.error_message = error_message
        super().__init__(self.error_message)

    def __str__(self) -> str:
        return self.error_message


class DataIngestionError(NetworkThreatDetectionError):
    """Raised when raw CICIDS-2017 data cannot be located, read, or parsed."""


class DataValidationError(NetworkThreatDetectionError):
    """Raised when input data fails schema, type, or sanity-check validation."""


class PreprocessingError(NetworkThreatDetectionError):
    """Raised when the cleaning / scaling / balancing pipeline fails."""


class FeatureSelectionError(NetworkThreatDetectionError):
    """Raised when SelectKBest fitting or transformation fails."""


class ModelTrainingError(NetworkThreatDetectionError):
    """Raised when Random Forest, XGBoost, or Voting Ensemble training fails."""


class ModelEvaluationError(NetworkThreatDetectionError):
    """Raised when computing evaluation metrics or plots fails."""


class ExplainabilityError(NetworkThreatDetectionError):
    """Raised when SHAP value computation or plotting fails."""


class InferenceError(NetworkThreatDetectionError):
    """Raised when loading artifacts or running predictions fails."""


class ArtifactNotFoundError(NetworkThreatDetectionError):
    """Raised when a required trained artifact (.pkl/.json) is missing."""
