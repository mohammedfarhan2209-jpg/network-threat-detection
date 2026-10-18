"""
pipeline.py
===========
End-to-end training pipeline orchestrator (CLI entry point).

Executes every stage described in the project's "Proposed Method"
(Slides 12-13):

    1. Data intake (real CICIDS-2017 CSVs, or synthetic demo data)
    2. Preprocessing (clean -> encode -> scale -> SMOTE balance)
    3. Feature selection (SelectKBest, top-30)
    4. Model training (Random Forest + XGBoost + Voting Ensemble, 5-fold CV)
    5. Evaluation (accuracy, precision, recall, F1, ROC-AUC, confusion matrix)
    6. SHAP explainability artifact generation
    7. Persist every artifact as .pkl / .json for the Streamlit dashboard

Usage
-----
    # Train on synthetic demo data (no download required):
    python -m src.pipeline --use-synthetic --n-rows 60000

    # Train on real CICIDS-2017 CSVs placed under data/raw/:
    python -m src.pipeline --data-dir data/raw

    # Quick smoke-test run (small data, no cross-validation, no SHAP plot):
    python -m src.pipeline --use-synthetic --n-rows 4000 --no-cv --no-shap-plot
"""

from __future__ import annotations

import argparse
import sys
import time

from src.config import (
    RAW_DATA_DIR,
    SAMPLE_DATASET_PATH,
    TARGET_ACCURACY,
    TARGET_COLUMN,
)
from src.data.loader import load_cicids_directory
from src.data.synthetic import generate_synthetic_dataset
from src.exceptions import NetworkThreatDetectionError
from src.features.selector import FeatureSelector
from src.logger import get_logger
from src.models.evaluate import (
    evaluate_model,
    plot_confusion_matrix,
    plot_roc_curves,
    save_metrics,
)
from src.models.train import save_models, train_models
from src.preprocessing.preprocess import DataPreprocessor

logger = get_logger(__name__, log_file="logs/training.log")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the Network Traffic Threat Detection ML pipeline."
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=str(RAW_DATA_DIR),
        help="Directory containing raw CICIDS-2017 CSV files (default: data/raw).",
    )
    parser.add_argument(
        "--use-synthetic",
        action="store_true",
        help="Train on a synthetically generated CICIDS-2017-style dataset instead "
        "of real files (useful for demos, tests, and CI without a multi-GB download).",
    )
    parser.add_argument(
        "--n-rows",
        type=int,
        default=60_000,
        help="Number of rows to generate when --use-synthetic is set (default: 60000).",
    )
    parser.add_argument(
        "--no-cv",
        action="store_true",
        help="Skip 5-fold cross-validation (faster smoke-test runs).",
    )
    parser.add_argument(
        "--no-shap-plot",
        action="store_true",
        help="Skip generating the global SHAP summary plot (still saves the model).",
    )
    parser.add_argument(
        "--shap-sample-size",
        type=int,
        default=500,
        help="Number of test rows used to compute the SHAP summary plot (default: 500).",
    )
    return parser.parse_args(argv)


def run_pipeline(args: argparse.Namespace) -> None:
    pipeline_start = time.time()
    logger.info("=" * 70)
    logger.info("NETWORK TRAFFIC THREAT DETECTION — TRAINING PIPELINE START")
    logger.info("=" * 70)

    # ---------------------------------------------------------------- #
    # Step 1: Data Intake
    # ---------------------------------------------------------------- #
    if args.use_synthetic:
        logger.info("Step 1/6: Generating synthetic dataset (%d rows)...", args.n_rows)
        df = generate_synthetic_dataset(n_rows=args.n_rows)
    else:
        logger.info("Step 1/6: Loading real CICIDS-2017 data from %s...", args.data_dir)
        df = load_cicids_directory(args.data_dir)

    # ---------------------------------------------------------------- #
    # Step 2: Preprocessing
    # ---------------------------------------------------------------- #
    logger.info("Step 2/6: Running preprocessing pipeline (clean/scale/SMOTE)...")
    preprocessor = DataPreprocessor()
    split = preprocessor.run(df, target_column=TARGET_COLUMN)
    preprocessor.save_artifacts()

    # ---------------------------------------------------------------- #
    # Step 3: Feature Selection
    # ---------------------------------------------------------------- #
    logger.info("Step 3/6: Selecting top-K features with SelectKBest...")
    selector = FeatureSelector()
    X_train_selected = selector.fit_transform(split.X_train, split.y_train)
    X_val_selected = selector.transform(split.X_val)
    X_test_selected = selector.transform(split.X_test)
    selector.save()

    logger.info("Top 10 selected features by score:")
    for feat, score in selector.top_features_ranked(10):
        logger.info("  %-35s score=%.2f", feat, score)

    # ---------------------------------------------------------------- #
    # Step 4: Model Training
    # ---------------------------------------------------------------- #
    logger.info("Step 4/6: Training Random Forest + XGBoost + Voting Ensemble...")
    result = train_models(
        X_train_selected, split.y_train, run_cross_validation=not args.no_cv
    )
    save_models(result)

    # ---------------------------------------------------------------- #
    # Step 5: Evaluation
    # ---------------------------------------------------------------- #
    logger.info("Step 5/6: Evaluating models on held-out test set...")
    eval_results = {}
    for name, model in (
        ("random_forest", result.random_forest),
        ("xgboost", result.xgboost_model),
        ("voting_ensemble", result.voting_ensemble),
    ):
        eval_results[name] = evaluate_model(
            model, X_test_selected, split.y_test, split.class_names, model_name=name
        )

    plot_confusion_matrix(eval_results["voting_ensemble"])
    plot_roc_curves(result.voting_ensemble, X_test_selected, split.y_test, split.class_names)
    save_metrics(eval_results)

    ensemble_accuracy = eval_results["voting_ensemble"].accuracy
    if ensemble_accuracy >= TARGET_ACCURACY:
        logger.info(
            "✔ Target accuracy achieved: %.4f >= %.2f", ensemble_accuracy, TARGET_ACCURACY
        )
    else:
        logger.warning(
            "✘ Voting Ensemble accuracy %.4f is below the target of %.2f. "
            "Consider more training data, hyperparameter tuning, or more epochs.",
            ensemble_accuracy,
            TARGET_ACCURACY,
        )

    # ---------------------------------------------------------------- #
    # Step 6: Explainable AI (SHAP)
    # ---------------------------------------------------------------- #
    if not args.no_shap_plot:
        logger.info("Step 6/6: Generating global SHAP summary plot...")
        try:
            from src.explainability.shap_explainer import ThreatExplainer

            sample_size = min(args.shap_sample_size, len(X_test_selected))
            X_shap_sample = X_test_selected.sample(n=sample_size, random_state=42)
            explainer = ThreatExplainer(
                result.xgboost_model, selector.selected_features_, split.class_names
            )
            explainer.plot_summary(X_shap_sample)
        except NetworkThreatDetectionError as exc:
            logger.warning("SHAP summary plot skipped: %s", exc)
    else:
        logger.info("Step 6/6: Skipped SHAP summary plot (--no-shap-plot).")

    # ---------------------------------------------------------------- #
    # Persist a small sample of the raw data for the dashboard demo mode.
    # ---------------------------------------------------------------- #
    if args.use_synthetic:
        sample_cols = df.columns
        df.sample(n=min(2000, len(df)), random_state=42)[sample_cols].to_csv(
            SAMPLE_DATASET_PATH, index=False
        )
        logger.info("Saved dashboard demo sample to %s", SAMPLE_DATASET_PATH)

    elapsed = time.time() - pipeline_start
    logger.info("=" * 70)
    logger.info("PIPELINE COMPLETE in %.2f seconds", elapsed)
    logger.info(
        "Voting Ensemble — accuracy=%.4f | precision=%.4f | recall=%.4f | f1=%.4f | roc_auc=%s",
        eval_results["voting_ensemble"].accuracy,
        eval_results["voting_ensemble"].precision_macro,
        eval_results["voting_ensemble"].recall_macro,
        eval_results["voting_ensemble"].f1_macro,
        eval_results["voting_ensemble"].roc_auc_macro,
    )
    logger.info("Artifacts saved under: models/ and reports/")
    logger.info("Launch the dashboard with: streamlit run dashboard/app.py")
    logger.info("=" * 70)


def main() -> None:
    args = parse_args()
    try:
        run_pipeline(args)
    except NetworkThreatDetectionError as exc:
        logger.error("Pipeline failed: %s", exc)
        sys.exit(1)
    except Exception as exc:  # noqa: BLE001
        logger.exception("Unexpected error during pipeline execution: %s", exc)
        sys.exit(1)


if __name__ == "__main__":
    main()
