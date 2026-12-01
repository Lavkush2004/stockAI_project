"""
K-Nearest Neighbors Classifier for stockAI
Implements KNN with hyperparameter tuning support.
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, Optional
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import logging

from models.base import BaseClassifier

logger = logging.getLogger(__name__)


class KNNClassifier(BaseClassifier):
    """KNN classifier with automatic scaling."""

    def __init__(self, config: Optional[Dict] = None, **kwargs):
        default_config = {
            'n_neighbors': 5,
            'weights': 'distance',  # 'uniform' or 'distance'
            'metric': 'minkowski',
            'p': 2,  # Euclidean
            'n_jobs': -1
        }

        if config:
            default_config.update(config)
        if kwargs:
            default_config.update(kwargs)

        super().__init__('knn', default_config)
        self.classes_ = ['HOLD', 'BUY', 'SELL']
        self.scaler = StandardScaler()
        self.pipeline = None

    def fit(self, X: pd.DataFrame, y: pd.Series,
            X_val: Optional[pd.DataFrame] = None,
            y_val: Optional[pd.Series] = None,
            **kwargs) -> 'KNNClassifier':
        """Train KNN classifier with scaling."""
        self.feature_names = X.columns.tolist()

        # Preserve class order as HOLD, BUY, SELL
        self.classes_ = ['HOLD', 'BUY', 'SELL']

        # Create pipeline with scaler
        self.pipeline = Pipeline([
            ('scaler', self.scaler),
            ('knn', KNeighborsClassifier(**{k: v for k, v in self.config.items() if k != 'n_jobs'}))
        ])

        # Set n_jobs on the KNN step
        self.pipeline.named_steps['knn'].n_jobs = self.config.get('n_jobs', -1)

        self.pipeline.fit(X, y)
        self.is_fitted = True

        logger.info(f"KNN trained with n_neighbors={self.config.get('n_neighbors')}")
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict class labels."""
        if not self.is_fitted:
            raise ValueError("Model not fitted yet")

        return self.pipeline.predict(X)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Predict class probabilities."""
        if not self.is_fitted:
            raise ValueError("Model not fitted yet")

        return self.pipeline.predict_proba(X)

    def get_params(self, deep: bool = True) -> Dict:
        if self.pipeline:
            return self.pipeline.named_steps['knn'].get_params(deep=deep)
        return self.config.copy()

    def set_params(self, **params) -> 'KNNClassifier':
        self.config.update(params)
        if self.pipeline:
            self.pipeline.named_steps['knn'].set_params(**params)
        return self

    @staticmethod
    def get_param_distributions() -> Dict[str, Any]:
        """Get parameter distributions for RandomizedSearchCV."""
        from scipy.stats import randint, uniform

        return {
            'n_neighbors': randint(3, 50),
            'weights': ['uniform', 'distance'],
            'metric': ['euclidean', 'manhattan', 'chebyshev', 'minkowski'],
            'p': [1, 2],  # Only for minkowski
        }

    @staticmethod
    def get_default_params() -> Dict[str, Any]:
        return {
            'n_neighbors': 5,
            'weights': 'distance',
            'metric': 'minkowski',
            'p': 2,
            'n_jobs': -1
        }


def create_knn_classifier(config: Optional[Dict] = None) -> KNNClassifier:
    """Factory function."""
    return KNNClassifier(config)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    # Quick test
    from sklearn.datasets import make_classification
    from sklearn.model_selection import train_test_split

    X, y = make_classification(n_samples=1000, n_features=20, n_classes=3, n_informative=10)
    X = pd.DataFrame(X, columns=[f'feat_{i}' for i in range(20)])
    y = pd.Series(y)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    clf = create_knn_classifier()
    clf.fit(X_train, y_train)

    preds = clf.predict(X_test)
    probs = clf.predict_proba(X_test)

    print(f"Predictions shape: {preds.shape}")
    print(f"Probabilities shape: {probs.shape}")
    print(f"Accuracy: {(preds == y_test.values).mean():.4f}")
