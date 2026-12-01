"""
Linear/Regularized Regression Models for stockAI
Implements LinearRegression, Ridge, Lasso, ElasticNet with prediction intervals.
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
            'model_type': 'ridge',  # 'linear', 'ridge', 'lasso', 'elasticnet'
            'alpha': 1.0,
            'l1_ratio': 0.5,  # For ElasticNet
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
        """Create the appropriate linear model."""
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
        """Train linear regressor."""
        self.feature_names = X.columns.tolist()

        # Create and fit scaler
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X)

        # Create and fit model
        model = self._create_model()
        self.model = model
        self.model.fit(X_scaled, y)

        # Compute residuals for prediction intervals
        y_pred = self.model.predict(X_scaled)
        self.residuals = y - y_pred
        self.residual_std = np.std(self.residuals)

        self.is_fitted = True
        logger.info(f"{self.config['model_type'].capitalize()} trained, residual_std={self.residual_std:.4f}")
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict values."""
        if not self.is_fitted:
            raise ValueError("Model not fitted yet")

        X_scaled = self.scaler.transform(X)
        return self.model.predict(X_scaled)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """
        Predict prediction intervals using residual standard deviation.
        Returns shape (n_samples, 2) for [lower, upper] bounds.
        """
        if not self.is_fitted:
            raise ValueError("Model not fitted yet")

        preds = self.predict(X)

        # Use residual std for intervals (assuming normal distribution)
        # 95% interval: ±1.96 * sigma
        z = 1.96
        lower = preds - z * self.residual_std
        upper = preds + z * self.residual_std

        return np.column_stack([lower, upper])

    def get_feature_importance(self) -> pd.Series:
        """Get feature coefficients as importance."""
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
        """Get parameter distributions for RandomizedSearchCV."""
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


def create_linear_regressor(config: Optional[Dict] = None) -> LinearRegressor:
    """Factory function."""
    return LinearRegressor(config)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    # Quick test
    from sklearn.datasets import make_regression
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import mean_absolute_error, mean_squared_error

    X, y = make_regression(n_samples=1000, n_features=20, noise=0.1)
    X = pd.DataFrame(X, columns=[f'feat_{i}' for i in range(20)])
    y = pd.Series(y)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    for model_type in ['linear', 'ridge', 'lasso', 'elasticnet']:
        reg = create_linear_regressor({'model_type': model_type})
        reg.fit(X_train, y_train)

        preds = reg.predict(X_test)
        intervals = reg.predict_proba(X_test)

        mae = mean_absolute_error(y_test, preds)
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        coverage = np.mean((y_test >= intervals[:, 0]) & (y_test <= intervals[:, 1]))

        print(f"{model_type}: MAE={mae:.4f}, RMSE={rmse:.4f}, Coverage={coverage:.4f}")