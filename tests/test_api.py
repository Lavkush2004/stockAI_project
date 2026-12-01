"""
Tests for API
"""

import pytest
from fastapi.testclient import TestClient
import json

# Add project root to path
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Mock the predictor for testing
from unittest.mock import MagicMock, patch


@pytest.fixture
def mock_predictor():
    """Create a mock predictor."""
    predictor = MagicMock()

    # Mock classification prediction
    predictor.predict_classification.return_value = {
        'prediction': 'HOLD',
        'prediction_class': 0,
        'probabilities': {'HOLD': 0.7, 'BUY': 0.2, 'SELL': 0.1},
        'confidence': 0.7,
        'is_confident': True,
        'confidence_threshold': 0.6
    }

    # Mock regression prediction
    predictor.predict_regression.return_value = {
        'predicted_price': 1500.0,
        'prediction_interval': {'lower': 1480.0, 'upper': 1520.0, 'confidence_level': 0.95},
        'interval_width': 40.0,
        'relative_width': 0.0267
    }
    predictor.predict_batch.return_value = {
        'classification': [predictor.predict_classification.return_value] * 2,
        'regression': [predictor.predict_regression.return_value] * 2,
    }

    # Mock metadata
    predictor.cls_meta = MagicMock()
    predictor.cls_meta.model_name = "xgboost_calibrated"
    predictor.cls_meta.task_type = "classification"
    predictor.cls_meta.training_date = None
    predictor.cls_meta.feature_names = ['feat1', 'feat2']
    predictor.cls_meta.metrics = {'accuracy': 0.8}

    predictor.reg_meta = MagicMock()
    predictor.reg_meta.model_name = "xgboost_reg"
    predictor.reg_meta.task_type = "regression"
    predictor.reg_meta.training_date = None
    predictor.reg_meta.feature_names = ['feat1', 'feat2']
    predictor.reg_meta.metrics = {'mae': 10.5}

    return predictor


@pytest.fixture
def client(mock_predictor):
    """Create test client with mocked predictor."""
    from api import app
    from api.classification_api import get_predictor as get_cls_predictor
    from api.regression_api import get_predictor as get_reg_predictor
    from api.health import get_predictor as get_health_predictor

    app.dependency_overrides.update({
        get_cls_predictor: lambda: mock_predictor,
        get_reg_predictor: lambda: mock_predictor,
        get_health_predictor: lambda: mock_predictor,
    })
    try:
        yield TestClient(app)
    finally:
        app.dependency_overrides.clear()


class TestAPI:
    """Test API endpoints."""

    def test_root(self, client):
        """Test root endpoint."""
        response = client.get("/")
        assert response.status_code == 200
        data = response.json()
        assert data["name"] == "stockAI API"
        assert "endpoints" in data

    def test_health_check(self, client):
        """Test health check endpoint."""
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert "models_loaded" in data

    def test_classification_predict(self, client):
        """Test classification prediction endpoint."""
        # Minimal valid features
        features = {
            "RSI": 50.0,
            "MACD": 0.0,
            "MACD_Signal": 0.0,
            "BB_Upper": 1500.0,
            "BB_Middle": 1450.0,
            "BB_Lower": 1400.0,
            "Daily_Return": 0.01,
            "Open_Close_Diff": 5.0,
            "High_Low_Diff": 10.0,
            "MA_10": 1450.0,
            "MA_20": 1440.0,
            "MA_50": 1430.0,
            "Close_Lag_1": 1450.0,
            "Close_Lag_5": 1440.0,
            "Close_Lag_10": 1430.0,
            "Close_Lag_20": 1420.0,
            "Volume_Change": 0.1,
            "Volume_MA": 1000000,
            "NIFTY_Return": 0.005,
            "NIFTY_Volatility": 1.0,
            "SP500": 4000.0,
            "NASDAQ": 14000.0,
            "VIX": 20.0,
            "CRUDE_OIL": 70.0,
            "GOLD": 1800.0
        }

        response = client.post("/classification/predict", json=features)
        assert response.status_code == 200
        data = response.json()
        assert data["prediction"] in ["HOLD", "BUY", "SELL"]
        assert "probabilities" in data
        assert "confidence" in data

    def test_classification_predict_batch(self, client):
        """Test batch classification prediction."""
        features = {
            "RSI": 50.0,
            "MACD": 0.0,
            "MACD_Signal": 0.0,
            "BB_Upper": 1500.0,
            "BB_Middle": 1450.0,
            "BB_Lower": 1400.0,
            "Daily_Return": 0.01,
            "Open_Close_Diff": 5.0,
            "High_Low_Diff": 10.0,
            "MA_10": 1450.0,
            "MA_20": 1440.0,
            "MA_50": 1430.0,
            "Close_Lag_1": 1450.0,
            "Close_Lag_5": 1440.0,
            "Close_Lag_10": 1430.0,
            "Close_Lag_20": 1420.0,
            "Volume_Change": 0.1,
            "Volume_MA": 1000000,
            "NIFTY_Return": 0.005,
            "NIFTY_Volatility": 1.0,
            "SP500": 4000.0,
            "NASDAQ": 14000.0,
            "VIX": 20.0,
            "CRUDE_OIL": 70.0,
            "GOLD": 1800.0
        }

        response = client.post("/classification/predict/batch", json={"samples": [features, features]})
        assert response.status_code == 200
        data = response.json()
        assert len(data["predictions"]) == 2

    def test_regression_predict(self, client):
        """Test regression prediction endpoint."""
        features = {
            "RSI": 50.0,
            "MACD": 0.0,
            "MACD_Signal": 0.0,
            "BB_Upper": 1500.0,
            "BB_Middle": 1450.0,
            "BB_Lower": 1400.0,
            "Daily_Return": 0.01,
            "Open_Close_Diff": 5.0,
            "High_Low_Diff": 10.0,
            "MA_10": 1450.0,
            "MA_20": 1440.0,
            "MA_50": 1430.0,
            "Close_Lag_1": 1450.0,
            "Close_Lag_5": 1440.0,
            "Close_Lag_10": 1430.0,
            "Close_Lag_20": 1420.0,
            "Volume_Change": 0.1,
            "Volume_MA": 1000000,
            "NIFTY_Return": 0.005,
            "NIFTY_Volatility": 1.0,
            "SP500": 4000.0,
            "NASDAQ": 14000.0,
            "VIX": 20.0,
            "CRUDE_OIL": 70.0,
            "GOLD": 1800.0,
            "Open_df": 1445.0,
            "High_df": 1455.0,
            "Low_df": 1440.0,
            "Close_df": 1450.0,
            "Adj_Close": 1448.0,
            "NIFTY_Close": 18000.0,
            "SENSEX": 60000.0
        }

        response = client.post("/regression/predict", json=features)
        assert response.status_code == 200
        data = response.json()
        assert "predicted_price" in data
        assert "prediction_interval" in data
        assert data["prediction_interval"]["lower"] < data["prediction_interval"]["upper"]

    def test_regression_predict_batch(self, client):
        """Test batch regression prediction."""
        features = {
            "RSI": 50.0,
            "MACD": 0.0,
            "MACD_Signal": 0.0,
            "BB_Upper": 1500.0,
            "BB_Middle": 1450.0,
            "BB_Lower": 1400.0,
            "Daily_Return": 0.01,
            "Open_Close_Diff": 5.0,
            "High_Low_Diff": 10.0,
            "MA_10": 1450.0,
            "MA_20": 1440.0,
            "MA_50": 1430.0,
            "Close_Lag_1": 1450.0,
            "Close_Lag_5": 1440.0,
            "Close_Lag_10": 1430.0,
            "Close_Lag_20": 1420.0,
            "Volume_Change": 0.1,
            "Volume_MA": 1000000,
            "NIFTY_Return": 0.005,
            "NIFTY_Volatility": 1.0,
            "SP500": 4000.0,
            "NASDAQ": 14000.0,
            "VIX": 20.0,
            "CRUDE_OIL": 70.0,
            "GOLD": 1800.0,
            "Open_df": 1445.0,
            "High_df": 1455.0,
            "Low_df": 1440.0,
            "Close_df": 1450.0,
            "Adj_Close": 1448.0,
            "NIFTY_Close": 18000.0,
            "SENSEX": 60000.0
        }

        response = client.post("/regression/predict/batch", json={"samples": [features, features]})
        assert response.status_code == 200
        data = response.json()
        assert len(data["predictions"]) == 2

    def test_classification_features(self, client):
        """Test get classification features endpoint."""
        response = client.get("/classification/features")
        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, list)
        assert len(data) > 0

    def test_regression_features(self, client):
        """Test get regression features endpoint."""
        response = client.get("/regression/features")
        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, list)
        assert len(data) > 0

    def test_model_info(self, client):
        """Test model info endpoints."""
        response = client.get("/classification/model/info")
        assert response.status_code == 200
        data = response.json()
        assert data["model_name"] == "xgboost_calibrated"

        response = client.get("/regression/model/info")
        assert response.status_code == 200
        data = response.json()
        assert data["model_name"] == "xgboost_reg"

    def test_invalid_features(self, client):
        """Test validation error for invalid features."""
        # Missing required field
        features = {"RSI": 50.0}  # Missing many fields

        response = client.post("/classification/predict", json=features)
        assert response.status_code == 422  # Validation error

    def test_drift_detection(self, client, mock_predictor):
        """Test drift detection endpoint."""
        import numpy as np
        from api.health import _reference_stats
        # Populate reference stats
        _reference_stats['cls_RSI'] = {'values': np.random.randn(1000) * 10 + 50}
        _reference_stats['cls_MACD'] = {'values': np.random.randn(1000)}

        features = {"RSI": 55.0, "MACD": 0.5}
        response = client.get("/health/drift", params={"features": json.dumps(features)})
        # May be 503 if not initialized, or 200 if works
        assert response.status_code in [200, 503]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
