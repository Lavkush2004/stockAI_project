#!/usr/bin/env python3
import sys

print("Step 1: Import numpy and pandas")
import numpy as np
import pandas as pd

print("Step 2: Import typing")
from typing import Dict, Any, Optional, Tuple

print("Step 3: Import sklearn")
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.preprocessing import StandardScaler

print("Step 4: Import logging")
import logging

print("Step 5: Import models.base")
from models.base import BaseRegressor

print("All imports successful")

print("Step 6: Define LinearRegressor class")
class LinearRegressor(BaseRegressor):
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
            'ridge': Ridge(alpha=alpha, fit_intercept=fit_intercept, max_iter=max_iter, tol=tol, random_state=random_state),
            'lasso': Lasso(alpha=alpha, fit_intercept=fit_intercept, max_iter=max_iter, tol=tol, random_state=random_state),
            'elasticnet': ElasticNet(alpha=alpha, l1_ratio=l1_ratio, fit_intercept=fit_intercept, max_iter=max_iter, tol=tol, random_state=random_state)
        }
        if model_type not in models:
            raise ValueError(f'Unknown model_type: {model_type}')
        return models[model_type]

    def fit(self, X, y, X_val=None, y_val=None, **kwargs):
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
        return self

    def predict(self, X):
        if not self.is_fitted:
            raise ValueError('Model not fitted yet')
        X_scaled = self.scaler.transform(X)
        return self.model.predict(X_scaled)

    def predict_proba(self, X):
        if not self.is_fitted:
            raise ValueError('Model not fitted yet')
        preds = self.predict(X)
        z = 1.96
        lower = preds - z * self.residual_std
        upper = preds + z * self.residual_std
        return np.column_stack([lower, upper])

    def get_feature_importance(self):
        if not self.is_fitted:
            raise ValueError('Model not fitted yet')
        if hasattr(self.model, 'coef_'):
            coef = np.abs(self.model.coef_)
        else:
            coef = np.zeros(len(self.feature_names))
        return pd.Series(coef, index=self.feature_names).sort_values(ascending=False)

    def get_params(self):
        return self.config.copy()

    def set_params(self, **params):
        self.config.update(params)
        return self

    @staticmethod
    def get_param_distributions():
        from scipy.stats import loguniform, uniform
        return {
            'model_type': ['ridge', 'lasso', 'elasticnet'],
            'alpha': loguniform(1e-4, 100),
            'l1_ratio': uniform(0, 1),
        }

    @staticmethod
    def get_default_params():
        return {
            'model_type': 'ridge',
            'alpha': 1.0,
            'l1_ratio': 0.5,
            'fit_intercept': True,
            'max_iter': 10000,
            'tol': 1e-4,
            'random_state': 42
        }

print("LinearRegressor class defined")

def create_linear_regressor(config: Optional[Dict] = None) -> 'LinearRegressor':
    return LinearRegressor(config)

print("Module loaded successfully")

if __name__ == "__main__":
    reg = LinearRegressor()
    print("LinearRegressor instantiated")