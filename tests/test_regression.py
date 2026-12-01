"""
Tests for Regression Models
"""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import tempfile

# Add project root to path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models.regression.xgboost_reg import XGBoostRegressor
from models.regression.linear_reg import LinearRegressor


class TestRegressionModels:
    """Test all regression models."""

    @pytest.fixture
    def sample_data(self):
        """Create sample regression data."""
        n = 500
        X = pd.DataFrame({
            f'feat_{i}': np.random.randn(n) for i in range(20)
        })
        # Create somewhat predictable target
        y = X['feat_0'] * 2 + X['feat_1'] * -1 + np.random.randn(n) * 0.5
        return X, pd.Series(y)

    def test_xgboost_fit_predict(self, sample_data):
        """Test XGBoost regressor fit and predict."""
        X, y = sample_data

        X_train, X_test = X[:400], X[400:]
        y_train, y_test = y[:400], y[400:]

        reg = XGBoostRegressor({'n_estimators': 10, 'max_depth': 3})
        reg.fit(X_train, y_train, X_test, y_test)

        preds = reg.predict(X_test)
        intervals = reg.predict_proba(X_test)

        assert preds.shape == (len(X_test),)
        assert intervals.shape == (len(X_test), 2)
        assert np.all(intervals[:, 0] <= intervals[:, 1])
        assert reg.is_fitted

    def test_xgboost_interval_contains_true(self, sample_data):
        """Test that prediction intervals contain true values with reasonable coverage."""
        X, y = sample_data

        X_train, X_test = X[:400], X[400:]
        y_train, y_test = y[:400], y[400:]

        reg = XGBoostRegressor({'n_estimators': 50, 'max_depth': 3})
        reg.fit(X_train, y_train, X_test, y_test)

        lower, upper = reg.predict_proba(X_test).T
        coverage = np.mean((y_test >= lower) & (y_test <= upper))

        # Should have some coverage (not 0, not necessarily 95% with few trees)
        assert coverage > 0.1
        assert coverage <= 1.0

    def test_linear_regressor_types(self, sample_data):
        """Test all linear regressor types."""
        X, y = sample_data

        X_train, X_test = X[:400], X[400:]
        y_train, y_test = y[:400], y[400:]

        for model_type in ['linear', 'ridge', 'lasso', 'elasticnet']:
            reg = LinearRegressor({'model_type': model_type, 'alpha': 1.0})
            reg.fit(X_train, y_train)

            preds = reg.predict(X_test)
            intervals = reg.predict_proba(X_test)

            assert preds.shape == (len(X_test),)
            assert intervals.shape == (len(X_test), 2)
            assert reg.is_fitted

    def test_feature_importance(self, sample_data):
        """Test feature importance for regression."""
        X, y = sample_data

        reg = XGBoostRegressor({'n_estimators': 10})
        reg.fit(X, y)

        importance = reg.get_feature_importance()
        assert len(importance) == X.shape[1]

    def test_model_save_load(self, sample_data):
        """Test model save and load roundtrip."""
        X, y = sample_data

        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)

            reg = XGBoostRegressor({'n_estimators': 10})
            reg.fit(X, y)

            model_path = tmpdir / "model.joblib"
            reg.save(model_path)

            loaded_reg = XGBoostRegressor.load(model_path)

            assert loaded_reg.name == reg.name
            assert loaded_reg.feature_names == reg.feature_names
            assert loaded_reg.is_fitted

            preds_orig = reg.predict(X)
            preds_loaded = loaded_reg.predict(X)
            np.testing.assert_allclose(preds_orig, preds_loaded)

    def test_param_distributions(self):
        """Test parameter distributions for tuning."""
        xgb_dist = XGBoostRegressor.get_param_distributions()
        lin_dist = LinearRegressor.get_param_distributions()

        assert 'n_estimators' in xgb_dist
        assert 'model_type' in lin_dist
        assert 'alpha' in lin_dist


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
