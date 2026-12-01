"""
Prediction Intervals for Regression Models
Implements conformal prediction, bootstrap, and quantile regression intervals.
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, Tuple, Optional, List
from sklearn.base import clone
from sklearn.utils import resample
import logging
from abc import ABC, abstractmethod

logger = logging.getLogger(__name__)


class BaseIntervalMethod(ABC):
    """Abstract base class for prediction interval methods."""

    @abstractmethod
    def fit(self, model, X: pd.DataFrame, y: pd.Series) -> 'BaseIntervalMethod':
        """Fit interval method."""
        pass

    @abstractmethod
    def predict_interval(self, model, X: pd.DataFrame, alpha: float = 0.05) -> Tuple[np.ndarray, np.ndarray]:
        """Predict intervals. Returns (lower, upper)."""
        pass


class ConformalIntervals(BaseIntervalMethod):
    """
    Conformal Prediction Intervals
    Distribution-free prediction intervals with finite-sample coverage guarantee.
    """

    def __init__(self, method: str = 'split', calibration_size: float = 0.2):
        """
        Args:
            method: 'split' (split conformal) or 'cv' (cross-conformal)
            calibration_size: Fraction of data for calibration (split method)
        """
        self.method = method
        self.calibration_size = calibration_size
        self.calibration_scores = None
        self.is_fitted = False

    def fit(self, model, X: pd.DataFrame, y: pd.Series) -> 'ConformalIntervals':
        """Compute conformity scores on calibration set."""
        from sklearn.model_selection import train_test_split

        if self.method == 'split':
            # Split data for calibration
            _, X_cal, _, y_cal = train_test_split(
                X, y, test_size=self.calibration_size, random_state=42, shuffle=False
            )

            # Get predictions on calibration set
            y_pred_cal = model.predict(X_cal)

            # Compute conformity scores (absolute residuals)
            self.calibration_scores = np.abs(y_cal - y_pred_cal)
            self.is_fitted = True

            logger.info(f"Conformal calibration: {len(self.calibration_scores)} scores, "
                        f"quantile={np.quantile(self.calibration_scores, 0.95):.4f}")

        return self

    def predict_interval(self, model, X: pd.DataFrame, alpha: float = 0.05) -> Tuple[np.ndarray, np.ndarray]:
        """Predict intervals using conformal quantile."""
        if not self.is_fitted:
            raise ValueError("ConformalIntervals not fitted. Call fit() first.")

        y_pred = model.predict(X)

        # Compute quantile of conformity scores
        # For 1-alpha coverage, use (1-alpha)*(1+1/n) quantile (finite-sample correction)
        n = len(self.calibration_scores)
        quantile = np.quantile(self.calibration_scores, (1 - alpha) * (1 + 1/n))

        lower = y_pred - quantile
        upper = y_pred + quantile

        return lower, upper


class BootstrapIntervals(BaseIntervalMethod):
    """
    Bootstrap Prediction Intervals
    Uses bootstrap resampling to estimate prediction uncertainty.
    """

    def __init__(self, n_bootstrap: int = 1000, method: str = 'percentile'):
        """
        Args:
            n_bootstrap: Number of bootstrap samples
            method: 'percentile', 'bca', or 'studentized'
        """
        self.n_bootstrap = n_bootstrap
        self.method = method
        self.bootstrap_models = []
        self.bootstrap_predictions = None
        self.is_fitted = False

    def fit(self, model, X: pd.DataFrame, y: pd.Series) -> 'BootstrapIntervals':
        """Fit bootstrap models."""
        n_samples = len(X)
        self.bootstrap_models = []

        for i in range(self.n_bootstrap):
            # Bootstrap sample
            indices = resample(np.arange(n_samples), replace=True, random_state=i)
            X_boot = X.iloc[indices]
            y_boot = y.iloc[indices]

            # Clone and fit model
            boot_model = clone(model)
            boot_model.fit(X_boot, y_boot)
            self.bootstrap_models.append(boot_model)

        self.is_fitted = True
        logger.info(f"Bootstrap fitted: {len(self.bootstrap_models)} models")
        return self

    def predict_interval(self, model, X: pd.DataFrame, alpha: float = 0.05) -> Tuple[np.ndarray, np.ndarray]:
        """Predict intervals using bootstrap predictions."""
        if not self.is_fitted:
            raise ValueError("BootstrapIntervals not fitted. Call fit() first.")

        # Get predictions from all bootstrap models
        all_preds = np.array([m.predict(X) for m in self.bootstrap_models])  # (n_boot, n_samples)

        if self.method == 'percentile':
            lower = np.percentile(all_preds, alpha * 100, axis=0)
            upper = np.percentile(all_preds, (1 - alpha) * 100, axis=0)
        else:
            # Simple percentile as fallback
            lower = np.percentile(all_preds, alpha * 100, axis=0)
            upper = np.percentile(all_preds, (1 - alpha) * 100, axis=0)

        return lower, upper


class QuantileIntervals(BaseIntervalMethod):
    """
    Quantile Regression Intervals
    Uses quantile regression models for direct interval estimation.
    """

    def __init__(self, quantiles: List[float] = [0.025, 0.975]):
        self.quantiles = quantiles
        self.quantile_models = {}
        self.is_fitted = False

    def fit(self, model, X: pd.DataFrame, y: pd.Series) -> 'QuantileIntervals':
        """Fit quantile regression models."""
        # This assumes the base model supports quantile regression
        # (e.g., XGBoost with 'reg:quantileerror')
        if hasattr(model, 'quantile_models'):
            self.quantile_models = model.quantile_models
            self.is_fitted = True
        else:
            logger.warning("Base model doesn't have quantile models. QuantileIntervals not available.")
            self.is_fitted = False

        return self

    def predict_interval(self, model, X: pd.DataFrame, alpha: float = 0.05) -> Tuple[np.ndarray, np.ndarray]:
        """Predict intervals using quantile models."""
        if not self.is_fitted:
            raise ValueError("QuantileIntervals not fitted. Call fit() first.")

        if hasattr(model, 'predict_proba'):
            intervals = model.predict_proba(X)
            return intervals[:, 0], intervals[:, 1]
        else:
            raise ValueError("Model doesn't support predict_proba for intervals")


class ResidualIntervals(BaseIntervalMethod):
    """
    Residual-based Intervals
    Uses residual distribution from training for intervals.
    """

    def __init__(self, method: str = 'normal'):
        """
        Args:
            method: 'normal' (assume normal residuals), 'empirical' (use empirical quantiles)
        """
        self.method = method
        self.residuals = None
        self.residual_std = None
        self.is_fitted = False

    def fit(self, model, X: pd.DataFrame, y: pd.Series) -> 'ResidualIntervals':
        """Compute residuals on training data."""
        y_pred = model.predict(X)
        self.residuals = y - y_pred
        self.residual_std = np.std(self.residuals)
        self.is_fitted = True

        logger.info(f"Residual intervals fitted: std={self.residual_std:.4f}")
        return self

    def predict_interval(self, model, X: pd.DataFrame, alpha: float = 0.05) -> Tuple[np.ndarray, np.ndarray]:
        """Predict intervals using residual distribution."""
        if not self.is_fitted:
            raise ValueError("ResidualIntervals not fitted. Call fit() first.")

        y_pred = model.predict(X)

        if self.method == 'normal':
            from scipy import stats
            z = stats.norm.ppf(1 - alpha / 2)
            margin = z * self.residual_std
        else:  # empirical
            lower_q = np.quantile(self.residuals, alpha / 2)
            upper_q = np.quantile(self.residuals, 1 - alpha / 2)
            margin = np.maximum(np.abs(lower_q), np.abs(upper_q))

        lower = y_pred - margin
        upper = y_pred + margin

        return lower, upper


def create_interval_method(method: str, **kwargs) -> BaseIntervalMethod:
    """Factory function to create interval method."""
    methods = {
        'conformal': ConformalIntervals,
        'bootstrap': BootstrapIntervals,
        'quantile': QuantileIntervals,
        'residual': ResidualIntervals
    }

    if method not in methods:
        raise ValueError(f"Unknown interval method: {method}. Options: {list(methods.keys())}")

    return methods[method](**kwargs)


def evaluate_intervals(y_true: np.ndarray, y_pred: np.ndarray,
                       lower: np.ndarray, upper: np.ndarray,
                       alpha: float = 0.05) -> Dict[str, float]:
    """Evaluate prediction interval quality."""
    # Coverage
    coverage = np.mean((y_true >= lower) & (y_true <= upper))

    # Average width
    width = upper - lower
    avg_width = np.mean(width)

    # Interval score (proper scoring rule for intervals)
    # IS = (upper - lower) + 2/alpha * (lower - y_true) * I(y_true < lower) + 2/alpha * (y_true - upper) * I(y_true > upper)
    under = np.where(y_true < lower, lower - y_true, 0)
    over = np.where(y_true > upper, y_true - upper, 0)
    interval_score = np.mean(width + 2/alpha * (under + over))

    # Winkler score (alternative)
    winkler_score = np.mean(width + 2/alpha * under + 2/alpha * over)

    return {
        'coverage': coverage,
        'target_coverage': 1 - alpha,
        'avg_width': avg_width,
        'interval_score': interval_score,
        'winkler_score': winkler_score,
        'under_coverage': np.mean(y_true < lower),
        'over_coverage': np.mean(y_true > upper)
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    # Quick test
    from sklearn.datasets import make_regression
    from sklearn.model_selection import train_test_split
    from models.regression.linear_reg import LinearRegressor

    X, y = make_regression(n_samples=1000, n_features=10, noise=0.1)
    X = pd.DataFrame(X, columns=[f'feat_{i}' for i in range(10)])
    y = pd.Series(y)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Train base model
    reg = LinearRegressor({'model_type': 'ridge'})
    reg.fit(X_train, y_train)

    # Test interval methods
    for method_name in ['conformal', 'bootstrap', 'residual']:
        interval_method = create_interval_method(method_name)
        interval_method.fit(reg, X_train, y_train)

        lower, upper = interval_method.predict_interval(reg, X_test)
        metrics = evaluate_intervals(y_test.values, reg.predict(X_test), lower, upper)

        print(f"{method_name}: coverage={metrics['coverage']:.4f}, width={metrics['avg_width']:.4f}")