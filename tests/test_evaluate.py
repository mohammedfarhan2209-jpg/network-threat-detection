"""Unit tests for src.models.evaluate."""

from __future__ import annotations

from sklearn.ensemble import RandomForestClassifier

from src.config import FeatureSelectionConfig, PreprocessingConfig
from src.features.selector import FeatureSelector
from src.models.evaluate import evaluate_model, plot_confusion_matrix, save_metrics
from src.preprocessing.preprocess import DataPreprocessor


def test_evaluate_model_produces_all_required_metrics(small_synthetic_df, tmp_path):
    preprocessor = DataPreprocessor(config=PreprocessingConfig(apply_smote=False))
    split = preprocessor.run(small_synthetic_df)

    selector = FeatureSelector(config=FeatureSelectionConfig(top_k=15))
    X_train = selector.fit_transform(split.X_train, split.y_train)
    X_test = selector.transform(split.X_test)

    model = RandomForestClassifier(n_estimators=20, random_state=42, n_jobs=-1)
    model.fit(X_train, split.y_train)

    result = evaluate_model(model, X_test, split.y_test, split.class_names, model_name="rf_test")

    assert 0.0 <= result.accuracy <= 1.0
    assert 0.0 <= result.precision_macro <= 1.0
    assert 0.0 <= result.recall_macro <= 1.0
    assert 0.0 <= result.f1_macro <= 1.0
    assert result.roc_auc_macro is None or 0.0 <= result.roc_auc_macro <= 1.0
    assert len(result.confusion_matrix) == len(split.class_names)
    assert len(result.confusion_matrix[0]) == len(split.class_names)


def test_plot_confusion_matrix_creates_file(small_synthetic_df, tmp_path):
    preprocessor = DataPreprocessor(config=PreprocessingConfig(apply_smote=False))
    split = preprocessor.run(small_synthetic_df)
    selector = FeatureSelector(config=FeatureSelectionConfig(top_k=10))
    X_train = selector.fit_transform(split.X_train, split.y_train)
    X_test = selector.transform(split.X_test)

    model = RandomForestClassifier(n_estimators=15, random_state=42, n_jobs=-1)
    model.fit(X_train, split.y_train)
    result = evaluate_model(model, X_test, split.y_test, split.class_names, model_name="rf_test")

    output_path = tmp_path / "cm.png"
    saved_path = plot_confusion_matrix(result, output_path=str(output_path))
    assert output_path.exists()
    assert saved_path == str(output_path)


def test_save_metrics_writes_valid_json(small_synthetic_df, tmp_path):
    preprocessor = DataPreprocessor(config=PreprocessingConfig(apply_smote=False))
    split = preprocessor.run(small_synthetic_df)
    selector = FeatureSelector(config=FeatureSelectionConfig(top_k=10))
    X_train = selector.fit_transform(split.X_train, split.y_train)
    X_test = selector.transform(split.X_test)

    model = RandomForestClassifier(n_estimators=15, random_state=42, n_jobs=-1)
    model.fit(X_train, split.y_train)
    result = evaluate_model(model, X_test, split.y_test, split.class_names, model_name="rf_test")

    output_path = tmp_path / "metrics.json"
    save_metrics({"rf_test": result}, output_path=str(output_path))

    import json

    with open(output_path) as f:
        payload = json.load(f)
    assert "rf_test" in payload
    assert "accuracy" in payload["rf_test"]
