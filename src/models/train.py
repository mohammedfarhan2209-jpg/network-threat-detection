"""
train.py
========
Module 3: Machine Learning Model Training (Slide 18).

Trains the two base learners specified in the project proposal:

  * Random Forest Classifier  (Slide 17) — an ensemble of decision trees
    trained on bootstrap samples with random feature subsets; resilient to
    overfitting and handles high-dimensional tabular data well.
  * XGBoost Classifier         (Slide 17) — sequential gradient-boosted
    trees, each correcting the errors of the previous one; fast and
    highly accurate on tabular network-flow data.

...and combines them into a soft-voting `VotingClassifier` ensemble
(Slide 6, Slide 12, Slide 15), validated with stratified K-fold
cross-validation, then persists every artifact with `joblib` (Slide 12,
Step 4: "Save trained model as .pkl file using joblib").
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score

from src.config import (
    RF_MODEL_PATH,
    VOTING_MODEL_PATH,
    XGB_MODEL_PATH,
    random_forest_config,
    training_config,
    xgboost_config,
)
from src.exceptions import ModelTrainingError
from src.logger import get_logger

logger = get_logger(__name__)


@dataclass
class TrainingResult:
    """Container summarising the outcome of a training run."""

    random_forest: RandomForestClassifier
    xgboost_model: Any
    voting_ensemble: VotingClassifier
    cv_scores: dict[str, list[float]] = field(default_factory=dict)
    training_time_seconds: float = 0.0


def _build_random_forest() -> RandomForestClassifier:
    cfg = random_forest_config
    return RandomForestClassifier(
        n_estimators=cfg.n_estimators,
        max_depth=cfg.max_depth,
        min_samples_split=cfg.min_samples_split,
        min_samples_leaf=cfg.min_samples_leaf,
        max_features=cfg.max_features,
        class_weight=cfg.class_weight,
        n_jobs=cfg.n_jobs,
        random_state=cfg.random_state,
    )


def _build_xgboost():
    try:
        from xgboost import XGBClassifier
    except ImportError as exc:
        raise ModelTrainingError(
            "xgboost is not installed. Run `pip install xgboost` to enable "
            "the XGBoost base learner and Voting Ensemble."
        ) from exc

    cfg = xgboost_config
    return XGBClassifier(
        n_estimators=cfg.n_estimators,
        max_depth=cfg.max_depth,
        learning_rate=cfg.learning_rate,
        subsample=cfg.subsample,
        colsample_bytree=cfg.colsample_bytree,
        objective=cfg.objective,
        eval_metric=cfg.eval_metric,
        tree_method=cfg.tree_method,
        n_jobs=cfg.n_jobs,
        random_state=cfg.random_state,
    )


def build_voting_ensemble(
    rf: RandomForestClassifier | None = None, xgb_model: Any | None = None
) -> VotingClassifier:
    """Construct the soft-voting ensemble combining Random Forest + XGBoost
    (Slide 6, Objective 2: "Train a Voting Ensemble model combining Random
    Forest + XGBoost")."""
    rf = rf if rf is not None else _build_random_forest()
    xgb_model = xgb_model if xgb_model is not None else _build_xgboost()
    cfg = training_config
    return VotingClassifier(
        estimators=[("random_forest", rf), ("xgboost", xgb_model)],
        voting=cfg.voting,
        weights=cfg.voting_weights,
        n_jobs=cfg.n_jobs,
    )


def cross_validate_model(
    model, X: pd.DataFrame, y: np.ndarray, cv_folds: int = training_config.cv_folds
) -> list[float]:
    """Run stratified K-fold cross-validation and return per-fold accuracy
    scores (Slide 12, Step 4: "5-fold cross-validation")."""
    try:
        skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
        scores = cross_val_score(model, X, y, cv=skf, scoring="accuracy", n_jobs=-1)
        return scores.tolist()
    except Exception as exc:  # noqa: BLE001
        raise ModelTrainingError(f"Cross-validation failed: {exc}") from exc


def train_models(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    run_cross_validation: bool = True,
    cv_folds: int = training_config.cv_folds,
) -> TrainingResult:
    """
    Train the Random Forest, XGBoost, and combined Voting Ensemble models.

    Returns
    -------
    TrainingResult
        Fitted models plus optional cross-validation scores and wall-clock
        training time.
    """
    logger.info(
        "Starting model training on %d samples, %d features, %d classes",
        len(X_train),
        X_train.shape[1],
        len(np.unique(y_train)),
    )
    start = time.time()
    cv_scores: dict[str, list[float]] = {}

    try:
        rf = _build_random_forest()
        xgb_model = _build_xgboost()
        voting = build_voting_ensemble(rf, xgb_model)

        if run_cross_validation:
            logger.info("Running %d-fold stratified cross-validation for Random Forest...", cv_folds)
            cv_scores["random_forest"] = cross_validate_model(
                _build_random_forest(), X_train, y_train, cv_folds
            )
            logger.info("Random Forest CV accuracy: %.4f (+/- %.4f)",
                        float(np.mean(cv_scores["random_forest"])),
                        float(np.std(cv_scores["random_forest"])))

            logger.info("Running %d-fold stratified cross-validation for XGBoost...", cv_folds)
            cv_scores["xgboost"] = cross_validate_model(
                _build_xgboost(), X_train, y_train, cv_folds
            )
            logger.info("XGBoost CV accuracy: %.4f (+/- %.4f)",
                        float(np.mean(cv_scores["xgboost"])),
                        float(np.std(cv_scores["xgboost"])))

        logger.info("Fitting Random Forest on full training set...")
        rf.fit(X_train, y_train)

        logger.info("Fitting XGBoost on full training set...")
        xgb_model.fit(X_train, y_train)

        logger.info("Fitting Voting Ensemble (soft voting: RF + XGBoost)...")
        voting.fit(X_train, y_train)

        elapsed = time.time() - start
        logger.info("Model training complete in %.2f seconds", elapsed)

        return TrainingResult(
            random_forest=rf,
            xgboost_model=xgb_model,
            voting_ensemble=voting,
            cv_scores=cv_scores,
            training_time_seconds=elapsed,
        )
    except ModelTrainingError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise ModelTrainingError(f"Model training failed: {exc}") from exc


def save_models(
    result: TrainingResult,
    rf_path: str = RF_MODEL_PATH,
    xgb_path: str = XGB_MODEL_PATH,
    voting_path: str = VOTING_MODEL_PATH,
) -> None:
    """Persist every trained model to disk with joblib (Slide 12, Step 4)."""
    joblib.dump(result.random_forest, rf_path)
    joblib.dump(result.xgboost_model, xgb_path)
    joblib.dump(result.voting_ensemble, voting_path)
    logger.info(
        "Saved models -> RF: %s | XGBoost: %s | Voting Ensemble: %s",
        rf_path,
        xgb_path,
        voting_path,
    )


def load_voting_ensemble(voting_path: str = VOTING_MODEL_PATH):
    """Load the persisted Voting Ensemble model for inference."""
    try:
        return joblib.load(voting_path)
    except FileNotFoundError as exc:
        raise ModelTrainingError(
            f"No trained model found at {voting_path}. Run the training "
            "pipeline first: `python -m src.pipeline`."
        ) from exc
