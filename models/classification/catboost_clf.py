"""
CatBoost Classifier for stockAI
Implements CatBoost with hyperparameter tuning support.
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, Optional, List
from catboost import CatBoostClassifier as CatBoost
import logging

from models.base import BaseClassifier

logger = logging.getLogger(__name__)


class CatBoostClassifier(BaseClassifier):
    """CatBoost classifier with stockAI integration."""

    def __init__(self, name: str = 'catboost', config: Optional[Dict] = None, **kwargs):
        default_config = {
            'iterations': 500,
            'depth': 6,
            'learning_rate': 0.1,
            'loss_function': 'MultiClass',
            'eval_metric': 'MultiClass',
            'random_seed': 42,
            'verbose': False,
            'early_stopping_rounds': 50,
            'thread_count': -1,
            'l2_leaf_reg': 3,
            'border_count': 254,
            'bagging_temperature': 1.0,
            'random_strength': 1.0
        }

        if config:
            default_config.update(config)
        if kwargs:
            default_config.update(kwargs)

        super().__init__(name, default_config)
        self.classes_ = ['HOLD', 'BUY', 'SELL']
        self.best_iteration = None
        self._class_to_idx = {c: i for i, c in enumerate(self.classes_)}
        self._idx_to_class = {i: c for i, c in enumerate(self.classes_)}

    def fit(self, X: pd.DataFrame, y: pd.Series,
            X_val: Optional[pd.DataFrame] = None,
            y_val: Optional[pd.Series] = None,
            **kwargs) -> 'CatBoostClassifier':
        """Train CatBoost classifier."""
        self.feature_names = X.columns.tolist()

        # Preserve class order as HOLD, BUY, SELL (not alphabetical)
        self.classes_ = ['HOLD', 'BUY', 'SELL']
        self._class_to_idx = {c: i for i, c in enumerate(self.classes_)}
        self._idx_to_class = {i: c for i, c in enumerate(self.classes_)}

        # Prepare parameters
        params = {k: v for k, v in self.config.items()
                  if k not in ['early_stopping_rounds', 'thread_count', 'verbose']}

        self.model = CatBoost(**params)

        # Train with validation if provided
        if X_val is not None and y_val is not None:
            self.model.fit(
                X, y,
                eval_set=(X_val, y_val),
                early_stopping_rounds=self.config.get('early_stopping_rounds', 50),
                verbose=self.config.get('verbose', False)
            )
            self.best_iteration = self.model.get_best_iteration()
        else:
            self.model.fit(X, y, verbose=self.config.get('verbose', False))
            self.best_iteration = self.model.tree_count_

        self.is_fitted = True

        logger.info(f"CatBoost trained: best_iteration={self.best_iteration}")
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict class labels."""
        if self.model is None:
            raise ValueError("Model not fitted yet")

        # Handle both DataFrame and numpy array inputs
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X, columns=self.feature_names)

        # CatBoost predict() returns class labels - ensure we get indices
        preds = self.model.predict(X, prediction_type='Class').flatten()

        # Handle both string labels and numeric indices - return indices for sklearn compatibility
        if preds.dtype.kind in ('U', 'O', 'S'):  # String type
            return np.array([self._class_to_idx.get(p, 0) for p in preds])
        else:  # Numeric indices
            return np.array([int(p) for p in preds])

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Predict class probabilities."""
        # Check if the underlying CatBoost model exists and is fitted
        if self.model is None:
            raise ValueError("Model not fitted yet")

        # Handle both DataFrame and numpy array inputs
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X, columns=self.feature_names)

        # predict_proba returns probabilities in class order (matching self.classes_)
        return self.model.predict_proba(X)

    def get_feature_importance(self, importance_type: str = 'PredictionValuesChange') -> pd.Series:
        """Get feature importance."""
        if not self.is_fitted:
            raise ValueError("Model not fitted yet")

        importance = self.model.get_feature_importance(type=importance_type)
        return pd.Series(importance, index=self.feature_names).sort_values(ascending=False)

    def get_params(self, deep: bool = True) -> Dict:
        if self.model:
            return self.model.get_params(deep=deep)
        return self.config.copy()

    def set_params(self, **params) -> 'CatBoostClassifier':
        self.config.update(params)
        return self

    @staticmethod
    def get_param_distributions() -> Dict[str, Any]:
        """Get parameter distributions for RandomizedSearchCV."""
        from scipy.stats import randint, uniform, loguniform

        return {
            'iterations': randint(100, 1000),
            'depth': randint(3, 12),
            'learning_rate': loguniform(0.01, 0.3),
            'l2_leaf_reg': loguniform(1e-2, 10),
            'bagging_temperature': uniform(0, 2),
            'random_strength': uniform(0, 2),
            'border_count': [32, 64, 128, 254],
        }

    @staticmethod
    def get_default_params() -> Dict[str, Any]:
        return {
            'loss_function': 'MultiClass',
            'eval_metric': 'MultiClass',
            'random_seed': 42,
            'verbose': False,
            'thread_count': -1
        }


def create_catboost_classifier(config: Optional[Dict] = None) -> CatBoostClassifier:
    """Factory function."""
    return CatBoostClassifier(config)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    # Quick test
    from sklearn.datasets import make_classification
    from sklearn.model_selection import train_test_split

    X, y = make_classification(n_samples=1000, n_features=20, n_classes=3, n_informative=10)
    X = pd.DataFrame(X, columns=[f'feat_{i}' for i in range(20)])
    y = pd.Series(y).map({0: 'HOLD', 1: 'BUY', 2: 'SELL'})

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    clf = create_catboost_classifier()
    clf.fit(X_train, y_train, X_test, y_test)

    preds = clf.predict(X_test)
    probs = clf.predict_proba(X_test)

    print(f"Predictions shape: {preds.shape}")
    print(f"Probabilities shape: {probs.shape}")
    print(f"Accuracy: {(preds == y_test.values).mean():.4f}")
    print(f"Feature importance:\n{clf.get_feature_importance().head(10)}")
