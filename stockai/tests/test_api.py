"""Contract tests for the frontend-facing FastAPI endpoints."""

from fastapi.testclient import TestClient

import stockai.api.main as api


class FakePredictionService:
    classification_features = ["RSI", "MACD"]
    regression_features = ["Close_df", "RSI"]
    reference_features = [1, 2, 3]
    regression_calibration_scores = [1.0, 2.0, 3.0]

    def predict_classification(self, features, return_probabilities=True, confidence_threshold=None):
        return {
            "predicted_class": "BUY",
            "probabilities": {"HOLD": 0.1, "BUY": 0.8, "SELL": 0.1}
            if return_probabilities else None,
            "confidence": 0.8,
            "confidence_flag": True,
            "model_version": "catboost_calibrated",
            "probabilities_calibrated": True,
            "drift_detected": False,
            "drift_score": 0.5,
        }

    def predict_regression(self, features, return_interval=True, confidence_level=0.95):
        return {
            "predicted_price": 1510.0,
            "prediction_interval": {"lower": 1450.0, "upper": 1570.0}
            if return_interval else None,
            "confidence_level": confidence_level if return_interval else None,
            "confidence_flag": True,
            "model_version": "xgboost",
            "drift_detected": False,
            "drift_score": 0.5,
        }

    def model_info(self):
        return {
            "classification": {"features": self.classification_features},
            "regression": {"features": self.regression_features},
        }


def client(monkeypatch):
    monkeypatch.setattr(api, "prediction_service", FakePredictionService())
    monkeypatch.setattr(api, "startup_error", None)
    return TestClient(api.app)


def test_health_and_frontend_discovery(monkeypatch):
    test_client = client(monkeypatch)

    health = test_client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "healthy"
    assert health.json()["models_loaded"] == {"classification": True, "regression": True}

    features = test_client.get("/features")
    assert features.json() == {
        "classification": ["RSI", "MACD"],
        "regression": ["Close_df", "RSI"],
    }
    assert test_client.get("/model/info").status_code == 200


def test_dashboard_and_assets_are_served(monkeypatch):
    test_client = client(monkeypatch)
    page = test_client.get("/")
    assert page.status_code == 200
    assert "stockAI — TCS market intelligence" in page.text
    assert 'id="prediction-form"' in page.text

    script = test_client.get("/assets/app.js")
    assert script.status_code == 200
    assert 'fetch(`/predict/${state.mode}`' in script.text


def test_classification_prediction_contract(monkeypatch):
    test_client = client(monkeypatch)
    response = test_client.post(
        "/predict/classification",
        json={"features": {"RSI": 45, "MACD": 1.2}},
    )

    assert response.status_code == 200
    assert response.json()["predicted_class"] == "BUY"
    assert response.json()["probabilities"]["BUY"] == 0.8
    assert response.json()["probabilities_calibrated"] is True


def test_regression_prediction_and_optional_interval(monkeypatch):
    test_client = client(monkeypatch)
    response = test_client.post(
        "/predict/regression",
        json={"features": {"Close_df": 1500, "RSI": 45}, "confidence_level": 0.9},
    )
    assert response.status_code == 200
    assert response.json()["prediction_interval"] == {"lower": 1450.0, "upper": 1570.0}
    assert response.json()["confidence_level"] == 0.9

    without_interval = test_client.post(
        "/predict/regression",
        json={
            "features": {"Close_df": 1500, "RSI": 45},
            "return_interval": False,
        },
    )
    assert without_interval.status_code == 200
    assert without_interval.json()["prediction_interval"] is None
