"""
Tests for Classification Models
"""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import tempfile

# Add project root to path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models.classification.xgboost_clf import XGBoostClassifier
from models.classification.knn_clf import KNNClassifier
from models.classification.catboost_clf import CatBoostClassifier


class TestClassificationModels:
    """Test all classification models."""

    @pytest.fixture
    def sample_data(self):
        """Create sample classification data."""
        n = 500
        X = pd.DataFrame({
            f'feat_{i}': np.random.randn(n) for i in range(20)
        })
        # Create somewhat predictable targets
        y = (X['feat_0'] + X['feat_1'] + np.random.randn(n) * 0.5 > 0).astype(int)
        y = y + (X['feat_2'] + np.random.randn(n) * 0.5 > 1).astype(int)
        y = np.clip(y, 0, 2)
        return X, pd.Series(y)

    def test_xgboost_fit_predict(self, sample_data):
        """Test XGBoost fit and predict."""
        X, y = sample_data

        # Split
        X_train, X_test = X[:400], X[400:]
        y_train, y_test = y[:400], y[400:]

        clf = XGBoostClassifier({'n_estimators': 10, 'max_depth': 3})
        clf.fit(X_train, y_train, X_test, y_test)

        # Predict
        preds = clf.predict(X_test)
        probas = clf.predict_proba(X_test)

        assert preds.shape == (len(X_test),)
        assert probas.shape == (len(X_test), 3)
        assert np.allclose(probas.sum(axis=1), 1.0)
        assert set(preds).issubset({0, 1, 2})
        assert clf.is_fitted

    def test_xgboost_feature_importance(self, sample_data):
        """Test XGBoost feature importance."""
        X, y = sample_data
        clf = XGBoostClassifier({'n_estimators': 10})
        clf.fit(X, y)

        importance = clf.get_feature_importance()
        assert len(importance) == X.shape[1]
        assert importance.index.tolist() == X.columns.tolist()

    def test_knn_fit_predict(self, sample_data):
        """Test KNN fit and predict."""
        X, y = sample_data

        X_train, X_test = X[:400], X[400:]
        y_train, y_test = y[:400], y[400:]

        clf = KNNClassifier({'n_neighbors': 5})
        clf.fit(X_train, y_train)

        preds = clf.predict(X_test)
        probas = clf.predict_proba(X_test)

        assert preds.shape == (len(X_test),)
        assert probas.shape == (len(X_test), 3)
        assert np.allclose(probas.sum(axis=1), 1.0)
        assert clf.is_fitted

    def test_catboost_fit_predict(self, sample_data):
        """Test CatBoost fit and predict."""
        X, y = sample_data

        X_train, X_test = X[:400], X[400:]
        y_train, y_test = y[:400], y[400:]

        clf = CatBoostClassifier({'iterations': 10, 'depth': 3, 'verbose': False})
        clf.fit(X_train, y_train, X_test, y_test)

        preds = clf.predict(X_test)
        probas = clf.predict_proba(X_test)

        assert preds.shape == (len(X_test),)
        assert probas.shape == (len(X_test), 3)
        assert np.allclose(probas.sum(axis=1), 1.0)
        assert clf.is_fitted

    def test_model_save_load(self, sample_data):
        """Test model save and load roundtrip."""
        X, y = sample_data

        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)

            # Train
            clf = XGBoostClassifier({'n_estimators': 10})
            clf.fit(X, y)

            # Save
            model_path = tmpdir / "model.joblib"
            clf.save(model_path)

            # Load
            loaded_clf = XGBoostClassifier.load(model_path)

            assert loaded_clf.name == clf.name
            assert loaded_clf.feature_names == clf.feature_names
            assert loaded_clf.is_fitted

            # Predictions should match
            preds_orig = clf.predict(X)
            preds_loaded = loaded_clf.predict(X)
            np.testing.assert_array_equal(preds_orig, preds_loaded)

    def test_param_distributions(self):
        """Test parameter distributions for tuning."""
        xgb_dist = XGBoostClassifier.get_param_distributions()
        knn_dist = KNNClassifier.get_param_distributions()
        cat_dist = CatBoostClassifier.get_param_distributions()

        assert 'n_estimators' in xgb_dist
        assert 'max_depth' in xgb_dist
        assert 'learning_rate' in xgb_dist

        assert 'n_neighbors' in knn_dist
        assert 'weights' in knn_dist

        assert 'iterations' in cat_dist
        assert 'depth' in cat_dist

    def test_set_get_params(self, sample_data):
        """Test set_params and get_params."""
        X, y = sample_data

        clf = XGBoostClassifier({'n_estimators': 10})
        clf.fit(X, y)

        params = clf.get_params()
        assert params['n_estimators'] == 10

        clf.set_params(n_estimators=20)
        params = clf.get_params()
        assert params['n_estimators'] == 20


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
