"""
test_predictor.py
==================
Integration tests for src.inference.predictor.ThreatPredictor.

To keep the test suite fast and dependency-light (no XGBoost/SMOTE required),
these tests train a small RandomForestClassifier and save it as a stand-in
for the Voting Ensemble artifact — the predictor's logic (loading artifacts,
aligning schema, scaling, feature-selecting, decoding labels) is identical
regardless of which sklearn-compatible estimator produced the .pkl file.
"""

from __future__ import annotations

import joblib
import pytest
from sklearn.ensemble import RandomForestClassifier

from src.config import FeatureSelectionConfig, PreprocessingConfig
from src.data.schema import CICIDS_FEATURE_COLUMNS
from src.exceptions import ArtifactNotFoundError
from src.features.selector import FeatureSelector
from src.inference.predictor import ThreatPredictor
from src.preprocessing.preprocess import DataPreprocessor


@pytest.fixture()
def trained_artifacts(tmp_path, synthetic_df):
    preprocessor = DataPreprocessor(config=PreprocessingConfig(apply_smote=False))
    split = preprocessor.run(synthetic_df)

    selector = FeatureSelector(config=FeatureSelectionConfig(top_k=20))
    X_train_selected = selector.fit_transform(split.X_train, split.y_train)
    X_test_selected = selector.transform(split.X_test)

    model = RandomForestClassifier(n_estimators=25, random_state=42, n_jobs=-1)
    model.fit(X_train_selected, split.y_train)

    scaler_path = tmp_path / "scaler.pkl"
    encoder_path = tmp_path / "label_encoder.pkl"
    selector_path = tmp_path / "selector.pkl"
    features_path = tmp_path / "features.json"
    model_path = tmp_path / "voting_ensemble.pkl"

    preprocessor.save_artifacts(str(scaler_path), str(encoder_path))
    selector.save(str(selector_path), str(features_path))
    joblib.dump(model, model_path)

    return {
        "model_path": str(model_path),
        "scaler_path": str(scaler_path),
        "label_encoder_path": str(encoder_path),
        "selector_path": str(selector_path),
        "features_path": str(features_path),
        "test_df": split.X_test,
        "class_names": split.class_names,
    }


def test_predictor_loads_artifacts_successfully(trained_artifacts):
    predictor = ThreatPredictor(
        model_path=trained_artifacts["model_path"],
        scaler_path=trained_artifacts["scaler_path"],
        label_encoder_path=trained_artifacts["label_encoder_path"],
        selector_path=trained_artifacts["selector_path"],
        features_path=trained_artifacts["features_path"],
    )
    assert set(predictor.class_names) == set(trained_artifacts["class_names"])


def test_predictor_missing_artifacts_raises(tmp_path):
    with pytest.raises(ArtifactNotFoundError):
        ThreatPredictor(
            model_path=str(tmp_path / "does_not_exist.pkl"),
            scaler_path=str(tmp_path / "does_not_exist2.pkl"),
            label_encoder_path=str(tmp_path / "does_not_exist3.pkl"),
            selector_path=str(tmp_path / "does_not_exist4.pkl"),
            features_path=str(tmp_path / "does_not_exist5.json"),
        )


def test_predict_returns_one_prediction_per_row(trained_artifacts, synthetic_df):
    predictor = ThreatPredictor(
        model_path=trained_artifacts["model_path"],
        scaler_path=trained_artifacts["scaler_path"],
        label_encoder_path=trained_artifacts["label_encoder_path"],
        selector_path=trained_artifacts["selector_path"],
        features_path=trained_artifacts["features_path"],
    )
    raw_input = synthetic_df.drop(columns=["Label"]).head(50)
    batch = predictor.predict(raw_input)

    assert len(batch.predictions) == 50
    assert len(batch.confidence) == 50
    assert batch.class_probabilities.shape[0] == 50
    assert all(0.0 <= c <= 1.0 for c in batch.confidence)
    assert all(pred in trained_artifacts["class_names"] for pred in batch.predictions)


def test_predict_handles_missing_columns_gracefully(trained_artifacts, synthetic_df):
    predictor = ThreatPredictor(
        model_path=trained_artifacts["model_path"],
        scaler_path=trained_artifacts["scaler_path"],
        label_encoder_path=trained_artifacts["label_encoder_path"],
        selector_path=trained_artifacts["selector_path"],
        features_path=trained_artifacts["features_path"],
    )
    partial_input = synthetic_df.drop(columns=["Label"]).head(10)
    partial_input = partial_input.drop(columns=CICIDS_FEATURE_COLUMNS[:5])
    batch = predictor.predict(partial_input)
    assert len(batch.predictions) == 10


def test_predict_single_row(trained_artifacts, synthetic_df):
    predictor = ThreatPredictor(
        model_path=trained_artifacts["model_path"],
        scaler_path=trained_artifacts["scaler_path"],
        label_encoder_path=trained_artifacts["label_encoder_path"],
        selector_path=trained_artifacts["selector_path"],
        features_path=trained_artifacts["features_path"],
    )
    row = synthetic_df.drop(columns=["Label"]).iloc[0].to_dict()
    result = predictor.predict_single(row)
    assert "prediction" in result
    assert "confidence" in result
    assert "probabilities" in result
    assert result["prediction"] in trained_artifacts["class_names"]
