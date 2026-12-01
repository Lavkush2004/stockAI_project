"""
XGBoost Classifier for stockAI
Implements classification with hyperparameter tuning support.
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, Optional, List
import xgboost as xgb
import logging

from models.base import BaseClassifier

logger = logging.getLogger(__name__)


class XGBoostClassifier(BaseClassifier):
    """XGBoost classifier with stockAI integration."""

    def __init__(self, config: Optional[Dict] = None, **kwargs):
        default_config = {
            'objective': 'multi:softprob',
            'num_class': 3,
            'eval_metric': 'mlogloss',
            'random_state': 42,
            'n_estimators': 500,
            'max_depth': 6,
            'learning_rate': 0.1,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'min_child_weight': 1,
            'gamma': 0,
            'reg_alpha': 0,
            'reg_lambda': 1,
            'n_jobs': -1,
            'verbosity': 0,
            'early_stopping_rounds': 50
        }

        if config:
            default_config.update(config)
        # Allow sklearn clone to pass params as kwargs
        if kwargs:
            default_config.update(kwargs)

        super().__init__('xgboost', default_config)
        self.classes_ = ['HOLD', 'BUY', 'SELL']
        self.best_iteration = None
        self._class_to_idx = {c: i for i, c in enumerate(self.classes_)}
        self._idx_to_class = {i: c for i, c in enumerate(self.classes_)}

    def _convert_labels(self, y: pd.Series) -> np.ndarray:
        """Convert string labels to integer indices."""
        return np.array([self._class_to_idx.get(v, 0) for v in y])

    def fit(self, X: pd.DataFrame, y: pd.Series,
            X_val: Optional[pd.DataFrame] = None,
            y_val: Optional[pd.Series] = None,
            **kwargs) -> 'XGBoostClassifier':
        """Train XGBoost classifier."""
        self.feature_names = X.columns.tolist()

        # Preserve class order as HOLD, BUY, SELL (not alphabetical)
        self.classes_ = ['HOLD', 'BUY', 'SELL']
        self._class_to_idx = {c: i for i, c in enumerate(self.classes_)}
        self._idx_to_class = {i: c for i, c in enumerate(self.classes_)}

        # Convert labels to integer indices for XGBoost
        y_idx = self._convert_labels(y)

        # Prepare data
        dtrain = xgb.DMatrix(X, label=y_idx, feature_names=self.feature_names)

        params = {k: v for k, v in self.config.items()
                  if k not in ['early_stopping_rounds', 'n_estimators', 'n_jobs', 'verbosity']}

        if X_val is not None and y_val is not None:
            y_val_idx = self._convert_labels(y_val)
            dval = xgb.DMatrix(X_val, label=y_val_idx, feature_names=self.feature_names)
            evals = [(dtrain, 'train'), (dval, 'val')]
            early_stopping = self.config.get('early_stopping_rounds', 50)
        else:
            evals = [(dtrain, 'train')]
            early_stopping = None

        # Train
        self.model = xgb.train(
            params,
            dtrain,
            num_boost_round=self.config.get('n_estimators', 500),
            evals=evals,
            early_stopping_rounds=early_stopping,
            verbose_eval=False
        )

        # best_iteration only exists when early stopping is used
        if early_stopping is not None:
            self.best_iteration = self.model.best_iteration
        else:
            self.best_iteration = self.config.get('n_estimators', 500) - 1
        self.is_fitted = True

        logger.info(f"XGBoost trained: best_iteration={self.best_iteration}")
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict class labels."""
        if self.model is None:
            raise ValueError("Model not fitted yet")

        # Handle both DataFrame and numpy array inputs
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X, columns=self.feature_names)

        dtest = xgb.DMatrix(X, feature_names=self.feature_names)
        probs = self.model.predict(dtest, iteration_range=(0, self.best_iteration + 1))
        return np.argmax(probs, axis=1)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Predict class probabilities."""
        if self.model is None:
            raise ValueError("Model not fitted yet")

        # Handle both DataFrame and numpy array inputs
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X, columns=self.feature_names)

        dtest = xgb.DMatrix(X, feature_names=self.feature_names)
        probs = self.model.predict(dtest, iteration_range=(0, self.best_iteration + 1))
        return probs

    def get_feature_importance(self, importance_type: str = 'gain') -> pd.Series:
        """Get feature importance."""
        if not self.is_fitted:
            raise ValueError("Model not fitted yet")

        importance = self.model.get_score(importance_type=importance_type)
        return pd.Series(importance, dtype=float).reindex(self.feature_names, fill_value=0.0)

    def get_params(self, deep: bool = True) -> Dict:
        return self.config.copy()

    def set_params(self, **params) -> 'XGBoostClassifier':
        self.config.update(params)
        return self

    @staticmethod
    def get_param_distributions() -> Dict[str, Any]:
        """Get parameter distributions for RandomizedSearchCV."""
        from scipy.stats import randint, uniform, loguniform

        return {
            'n_estimators': randint(100, 1000),
            'max_depth': randint(3, 12),
            'learning_rate': loguniform(0.01, 0.3),
            'subsample': uniform(0.6, 0.4),
            'colsample_bytree': uniform(0.6, 0.4),
            'min_child_weight': randint(1, 10),
            'gamma': loguniform(1e-4, 10),
            'reg_alpha': loguniform(1e-4, 10),
            'reg_lambda': loguniform(1e-4, 10),
        }

    @staticmethod
    def get_default_params() -> Dict[str, Any]:
        """Get default parameters."""
        return {
            'objective': 'multi:softprob',
            'num_class': 3,
            'eval_metric': 'mlogloss',
            'random_state': 42,
            'n_jobs': -1,
            'verbosity': 0
        }


def create_xgboost_classifier(config: Optional[Dict] = None) -> XGBoostClassifier:
    """Factory function."""
    return XGBoostClassifier(config)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    # Quick test
    from sklearn.datasets import make_classification
    from sklearn.model_selection import train_test_split

    X, y = make_classification(n_samples=1000, n_features=20, n_classes=3, n_informative=10)
    X = pd.DataFrame(X, columns=[f'feat_{i}' for i in range(20)])
    y = pd.Series(y)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    clf = create_xgboost_classifier()
    clf.fit(X_train, y_train, X_test, y_test)

    preds = clf.predict(X_test)
    probs = clf.predict_proba(X_test)

    print(f"Predictions shape: {preds.shape}")
    print(f"Probabilities shape: {probs.shape}")
    print(f"Accuracy: {(preds == y_test.values).mean():.4f}")
    print(f"Feature importance:\n{clf.get_feature_importance().head(10)}")
