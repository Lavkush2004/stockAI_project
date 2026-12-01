"""Integration checks against the project's checked-in prediction artifacts."""

from pathlib import Path

import pandas as pd
import pytest

from stockai.api.service import PredictionService


@pytest.fixture(scope="module")
def prediction_service():
    root = Path(__file__).resolve().parents[2]
    if not (root / "models/classification/catboost/catboost_model.joblib").is_file():
        pytest.skip("Trained model artifacts are not present")
    return PredictionService(project_root=root)


@pytest.fixture(scope="module")
def latest_features(prediction_service):
    data_path = prediction_service._path(prediction_service.settings.data.path)
    row = pd.read_csv(data_path).iloc[-1]
    features = row.to_dict()
    return features


def test_saved_models_load_with_expected_frontend_features(prediction_service):
    info = prediction_service.model_info()
    assert info["classification"]["features"] == prediction_service.classification_features
    assert info["regression"]["features"] == prediction_service.regression_features
    assert info["regression"]["calibration_samples"] > 0


def test_saved_models_return_valid_predictions(prediction_service, latest_features):
    classification = prediction_service.predict_classification(latest_features)
    regression = prediction_service.predict_regression(latest_features, confidence_level=0.9)

    assert classification["predicted_class"] in prediction_service.CLASS_NAMES
    assert abs(sum(classification["probabilities"].values()) - 1.0) < 1e-6
    assert classification["confidence"] == max(classification["probabilities"].values())
    assert regression["prediction_interval"]["lower"] <= regression["predicted_price"]
    assert regression["predicted_price"] <= regression["prediction_interval"]["upper"]
    assert regression["confidence_level"] == 0.9


def test_service_rejects_missing_model_features(prediction_service, latest_features):
    incomplete = dict(latest_features)
    incomplete.pop(prediction_service.classification_features[0])
    with pytest.raises(ValueError, match="Missing required classification features"):
        prediction_service.predict_classification(incomplete)
