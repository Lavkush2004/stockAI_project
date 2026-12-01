"""
XGBoost Regressor for stockAI
Implements regression with prediction intervals support.
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, Optional, Tuple
import xgboost as xgb
import logging

from models.base import BaseRegressor

logger = logging.getLogger(__name__)


class XGBoostRegressor(BaseRegressor):
    """XGBoost regressor with quantile regression for prediction intervals."""

    def __init__(self, config: Optional[Dict] = None):
        default_config = {
            'objective': 'reg:squarederror',
            'eval_metric': 'rmse',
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
            'early_stopping_rounds': 50,
            # Quantile regression for intervals
            'quantile_alpha': 0.025  # For 95% interval
        }

        if config:
            default_config.update(config)

        super().__init__('xgboost_reg', default_config)
        self.best_iteration = None
        self.quantile_models = {}  # Store lower/upper quantile models
        self.residual_quantiles = None

    def fit(self, X: pd.DataFrame, y: pd.Series,
            X_val: Optional[pd.DataFrame] = None,
            y_val: Optional[pd.Series] = None,
            **kwargs) -> 'XGBoostRegressor':
        """Train XGBoost regressor."""
        self.feature_names = X.columns.tolist()

        # Main model (mean prediction)
        dtrain = xgb.DMatrix(X, label=y, feature_names=self.feature_names)

        params = {k: v for k, v in self.config.items()
                  if k not in ['early_stopping_rounds', 'n_estimators', 'n_jobs', 'verbosity', 'quantile_alpha']}

        if X_val is not None and y_val is not None:
            dval = xgb.DMatrix(X_val, label=y_val, feature_names=self.feature_names)
            evals = [(dtrain, 'train'), (dval, 'val')]
            early_stopping = self.config.get('early_stopping_rounds', 50)
        else:
            evals = [(dtrain, 'train')]
            early_stopping = None

        self.model = xgb.train(
            params,
            dtrain,
            num_boost_round=self.config.get('n_estimators', 500),
            evals=evals,
            early_stopping_rounds=early_stopping,
            verbose_eval=False
        )

        self.best_iteration = (
            self.model.best_iteration
            if early_stopping is not None
            else self.config.get('n_estimators', 500) - 1
        )
        self.is_fitted = True

        # Keep a residual based interval available even when separate
        # quantile models are not requested. Validation residuals are
        # preferred; training residuals provide a fallback for simple fits.
        calibration_X = X_val if X_val is not None and y_val is not None else X
        calibration_y = y_val if X_val is not None and y_val is not None else y
        calibration_pred = self.predict(calibration_X)
        residuals = np.asarray(calibration_y).reshape(-1) - calibration_pred
        alpha = self.config.get('quantile_alpha', 0.025)
        self.residual_quantiles = np.quantile(residuals, [alpha, 1 - alpha])

        # Don't train quantile models during cross-validation (they don't pickle well)
        # Only train if explicitly requested (e.g., for final model)
        if kwargs.get('fit_quantiles', False):
            self._fit_quantile_models(X, y, X_val, y_val)

        logger.info(f"XGBoostRegressor trained: best_iteration={self.best_iteration}")
        return self

    def _fit_quantile_models(self, X: pd.DataFrame, y: pd.Series,
                              X_val: Optional[pd.DataFrame] = None,
                              y_val: Optional[pd.Series] = None):
        """Fit quantile regression models for lower/upper bounds."""
        alpha = self.config.get('quantile_alpha', 0.025)

        for q in [alpha, 1 - alpha]:
            params = {k: v for k, v in self.config.items()
                      if k not in ['early_stopping_rounds', 'n_estimators', 'n_jobs', 'verbosity', 'quantile_alpha']}
            params['objective'] = 'reg:quantileerror'
            params['quantile_alpha'] = q

            dtrain = xgb.DMatrix(X, label=y, feature_names=self.feature_names)

            if X_val is not None and y_val is not None:
                dval = xgb.DMatrix(X_val, label=y_val, feature_names=self.feature_names)
                evals = [(dtrain, 'train'), (dval, 'val')]
                early_stopping = self.config.get('early_stopping_rounds', 50)
            else:
                evals = [(dtrain, 'train')]
                early_stopping = None

            model = xgb.train(
                params,
                dtrain,
                num_boost_round=self.config.get('n_estimators', 500),
                evals=evals,
                early_stopping_rounds=early_stopping,
                verbose_eval=False
            )

            self.quantile_models[q] = model

        logger.info(f"Quantile models fitted for alpha={alpha}")

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict mean values."""
        if not self.is_fitted:
            raise ValueError("Model not fitted yet")

        dtest = xgb.DMatrix(X, feature_names=self.feature_names)
        return self.model.predict(dtest, iteration_range=(0, self.best_iteration + 1))

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """
        Predict prediction intervals.
        Returns shape (n_samples, 2) for [lower, upper] bounds.
        """
        if not self.is_fitted:
            raise ValueError("Model not fitted yet")

        alpha = self.config.get('quantile_alpha', 0.025)
        if alpha in self.quantile_models and 1 - alpha in self.quantile_models:
            dtest = xgb.DMatrix(X, feature_names=self.feature_names)
            lower = self.quantile_models[alpha].predict(dtest)
            upper = self.quantile_models[1 - alpha].predict(dtest)
        elif self.residual_quantiles is not None:
            predictions = self.predict(X)
            lower = predictions + self.residual_quantiles[0]
            upper = predictions + self.residual_quantiles[1]
        else:
            raise RuntimeError("Prediction intervals are unavailable; fit the model first.")

        return np.column_stack([lower, upper])

    def predict_interval(self, X: pd.DataFrame, alpha: float = 0.05) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Predict with confidence interval."""
        preds = self.predict(X)
        intervals = self.predict_proba(X)
        return preds, intervals[:, 0], intervals[:, 1]

    def get_feature_importance(self, importance_type: str = 'gain') -> pd.Series:
        """Get feature importance."""
        if not self.is_fitted:
            raise ValueError("Model not fitted yet")

        importance = self.model.get_score(importance_type=importance_type)
        return pd.Series(importance, dtype=float).reindex(self.feature_names, fill_value=0.0)

    def get_params(self) -> Dict:
        return self.config.copy()

    def set_params(self, **params) -> 'XGBoostRegressor':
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
        return {
            'objective': 'reg:squarederror',
            'eval_metric': 'rmse',
            'random_state': 42,
            'n_jobs': -1,
            'verbosity': 0
        }


def create_xgboost_regressor(config: Optional[Dict] = None) -> XGBoostRegressor:
    """Factory function."""
    return XGBoostRegressor(config)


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

    reg = create_xgboost_regressor()
    reg.fit(X_train, y_train, X_test, y_test)

    preds = reg.predict(X_test)
    intervals = reg.predict_proba(X_test)

    mae = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    coverage = np.mean((y_test >= intervals[:, 0]) & (y_test <= intervals[:, 1]))

    print(f"MAE: {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"Interval coverage: {coverage:.4f}")
    print(f"Feature importance:\n{reg.get_feature_importance().head(10)}")
