"""
Minimal LinearRegressor for testing
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, Optional, Tuple
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.preprocessing import StandardScaler
import logging

from models.base import BaseRegressor

logger = logging.getLogger(__name__)


class LinearRegressor(BaseRegressor):
    """Linear regression with regularization options."""

    def __init__(self, config: Optional[Dict] = None):
        default_config = {
            'model_type': 'ridge',
            'alpha': 1.0,
            'l1_ratio': 0.5,
            'fit_intercept': True,
            'max_iter': 10000,
            'tol': 1e-4,
            'random_state': 42
        }

        if config:
            default_config.update(config)

        super().__init__('linear_reg', default_config)
        self.scaler = StandardScaler()
        self.residuals = None
        self.residual_std = None

    def _create_model(self):
        model_type = self.config.get('model_type', 'ridge')
        alpha = self.config.get('alpha', 1.0)
        l1_ratio = self.config.get('l1_ratio', 0.5)
        max_iter = self.config.get('max_iter', 10000)
        tol = self.config.get('tol', 1e-4)
        random_state = self.config.get('random_state', 42)
        fit_intercept = self.config.get('fit_intercept', True)

        models = {
            'linear': LinearRegression(fit_intercept=fit_intercept),
            'ridge': Ridge(alpha=alpha, fit_intercept=fit_intercept, max_iter=max_iter,
                           tol=tol, random_state=random_state),
            'lasso': Lasso(alpha=alpha, fit_intercept=fit_intercept, max_iter=max_iter,
                           tol=tol, random_state=random_state),
            'elasticnet': ElasticNet(alpha=alpha, l1_ratio=l1_ratio, fit_intercept=fit_intercept,
                                      max_iter=max_iter, tol=tol, random_state=random_state)
        }

        if model_type not in models:
            raise ValueError(f"Unknown model_type: {model_type}. Options: {list(models.keys())}")

        return models[model_type]

    def fit(self, X: pd.DataFrame, y: pd.Series,
            X_val: Optional[pd.DataFrame] = None,
            y_val: Optional[pd.Series] = None,
            **kwargs) -> 'LinearRegressor':
        self.feature_names = X.columns.tolist()

        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X)

        model = self._create_model()
        self.model = model
        self.model.fit(X_scaled, y)

        y_pred = self.model.predict(X_scaled)
        self.residuals = y - y_pred
        self.residual_std = np.std(self.residuals)

        self.is_fitted = True
        logger.info(f"{self.config['model_type'].capitalize()} trained, residual_std={self.residual_std:.4f}")
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if not self.is_fitted:
            raise ValueError("Model not fitted yet")

        X_scaled = self.scaler.transform(X)
        return self.model.predict(X_scaled)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if not self.is_fitted:
            raise ValueError("Model not fitted yet")

        preds = self.predict(X)

        z = 1.96
        lower = preds - z * self.residual_std
        upper = preds + z * self.residual_std

        return np.column_stack([lower, upper])

    def get_feature_importance(self) -> pd.Series:
        if not self.is_fitted:
            raise ValueError("Model not fitted yet")

        if hasattr(self.model, 'coef_'):
            coef = np.abs(self.model.coef_)
        else:
            coef = np.zeros(len(self.feature_names))

        return pd.Series(coef, index=self.feature_names).sort_values(ascending=False)

    def get_params(self) -> Dict:
        return self.config.copy()

    def set_params(self, **params) -> 'LinearRegressor':
        self.config.update(params)
        return self

    @staticmethod
    def get_param_distributions() -> Dict[str, Any]:
        from scipy.stats import loguniform, uniform

        return {
            'model_type': ['ridge', 'lasso', 'elasticnet'],
            'alpha': loguniform(1e-4, 100),
            'l1_ratio': uniform(0, 1),
        }

    @staticmethod
    def get_default_params() -> Dict[str, Any]:
        return {
            'model_type': 'ridge',
            'alpha': 1.0,
            'l1_ratio': 0.5,
            'fit_intercept': True,
            'max_iter': 10000,
            'tol': 1e-4,
            'random_state': 42
        }


def create_linear_regressor(config: Optional[Dict] = None) -> 'LinearRegressor':
    return LinearRegressor(config)