"""
Hyperparameter Tuning for Regression Models
Implements RandomizedSearchCV with TimeSeriesSplit for all regressors.
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, List, Tuple, Optional, Callable
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.metrics import make_scorer, mean_absolute_error, mean_squared_error, mean_absolute_percentage_error
import joblib
import logging
import time
from pathlib import Path
import yaml

from models.regression.xgboost_reg import XGBoostRegressor
from models.regression.linear_reg import LinearRegressor
from models.base import ModelMetadata

logger = logging.getLogger(__name__)


# Scoring functions for regression
def mae_scorer(y_true, y_pred):
    return -mean_absolute_error(y_true, y_pred)  # Negative for maximization


def rmse_scorer(y_true, y_pred):
    return -np.sqrt(mean_squared_error(y_true, y_pred))


def mape_scorer(y_true, y_pred):
    return -mean_absolute_percentage_error(y_true, y_pred)


def directional_accuracy_scorer(y_true, y_pred):
    """Accuracy of predicting direction (up/down)."""
    direction_true = np.sign(np.diff(y_true, prepend=y_true[0]))
    direction_pred = np.sign(np.diff(y_pred, prepend=y_pred[0]))
    return np.mean(direction_true == direction_pred)


REGRESSION_SCORERS = {
    'mae': make_scorer(mae_scorer),
    'rmse': make_scorer(rmse_scorer),
    'mape': make_scorer(mape_scorer),
    'directional_accuracy': make_scorer(directional_accuracy_scorer),
    'neg_mean_absolute_error': 'neg_mean_absolute_error',
    'neg_root_mean_squared_error': 'neg_root_mean_squared_error',
    'neg_mean_absolute_percentage_error': 'neg_mean_absolute_percentage_error',
    'r2': 'r2'
}


class RegressionTuner:
    """Hyperparameter tuner for regression models."""

    def __init__(self, config_path: str = "config/settings.yaml"):
        with open(config_path) as f:
            self.config = yaml.safe_load(f)

        self.reg_config = self.config['regression']
        self.cv_config = self.reg_config['cv']
        self.tuning_config = self.reg_config['tuning']
        self.lstm_tuning_config = self.reg_config.get('lstm_tuning', {})
        self.metrics_config = self.reg_config['metrics']

        # CV splitter
        self.cv = TimeSeriesSplit(
            n_splits=self.cv_config['n_splits'],
            gap=self.cv_config.get('gap', 0)
        )

        # Scorers
        self.scorers = {k: REGRESSION_SCORERS[k] for k in self.metrics_config['secondary'] + [self.metrics_config['primary']]
                        if k in REGRESSION_SCORERS}

    def tune(self, model_name: str, X: pd.DataFrame, y: pd.Series,
             model_config: Optional[Dict] = None) -> Tuple[Any, Dict]:
        """
        Tune hyperparameters for a regression model.

        Returns:
            (best_estimator, cv_results)
        """
        # Get model class and param distributions
        model_map = {
            'xgboost': (XGBoostRegressor, XGBoostRegressor.get_param_distributions()),
            'linear': (LinearRegressor, LinearRegressor.get_param_distributions()),
        }

        if model_name not in model_map:
            raise ValueError(f"Unknown model: {model_name}")

        model_class, param_dist = model_map[model_name]

        # Merge default config with provided config
        default_params = model_class.get_default_params()
        if model_config:
            default_params.update(model_config)

        # Create model
        model = model_class(default_params)

        # Prefix params for pipeline (if using pipeline)
        param_dist_prefixed = {f'regressor__{k}': v for k, v in param_dist.items()}

        # RandomizedSearchCV
        search = RandomizedSearchCV(
            model,
            param_distributions=param_dist_prefixed,
            n_iter=self.tuning_config['n_iter'],
            cv=self.cv,
            scoring=self.scorers,
            refit=self.metrics_config['primary'],
            n_jobs=self.tuning_config['n_jobs'],
            verbose=self.tuning_config['verbose'],
            random_state=self.tuning_config['random_state'],
            return_train_score=True,
            error_score='raise'
        )

        logger.info(f"Starting hyperparameter tuning for {model_name}")
        logger.info(f"CV: {self.cv_config['n_splits']}-fold TimeSeriesSplit")
        logger.info(f"Param combinations: {self.tuning_config['n_iter']}")

        start_time = time.time()
        search.fit(X, y)
        duration = time.time() - start_time

        logger.info(f"Tuning completed in {duration:.1f}s")
        logger.info(f"Best {self.metrics_config['primary']}: {-search.best_score_:.4f}")
        logger.info(f"Best params: {search.best_params_}")

        cv_results = self._process_cv_results(search.cv_results_)

        return search.best_estimator_, cv_results

    def tune_lstm(self, X: pd.DataFrame, y: pd.Series,
                  model_config: Optional[Dict] = None) -> Tuple[Any, Dict]:
        """Tune LSTM hyperparameters using Optuna or grid search."""
        # Keep TensorFlow and the optional LSTM model out of the import path
        # for users who only use the XGBoost and linear regressors.
        from models.regression._lstm_reg import LSTMRegressor

        try:
            import optuna
        except ImportError:
            logger.warning("Optuna not available, using default LSTM config")
            model = LSTMRegressor(model_config or {})
            model.fit(X, y)
            return model, {'best_params': model_config or {}}

        # This is a placeholder for Optuna integration
        # In practice, you'd define an objective function
        logger.info("LSTM tuning with Optuna not fully implemented, using default config")
        model = LSTMRegressor(model_config or {})
        model.fit(X, y)
        return model, {'best_params': model_config or {}}

    def _process_cv_results(self, cv_results: Dict) -> Dict:
        """Process and summarize CV results."""
        primary = self.metrics_config['primary']

        processed = {
            'best_params': cv_results['params'][cv_results[f'rank_test_{primary}'].argmin()],
            'best_score': -cv_results[f'mean_test_{primary}'].min(),  # Negate for MAE/RMSE
            'cv_scores': {}
        }

        for scorer_name in self.scorers:
            mean_key = f'mean_test_{scorer_name}'
            std_key = f'std_test_{scorer_name}'
            if mean_key in cv_results:
                # For negative scorers, negate
                mean_vals = cv_results[mean_key]
                if 'neg_' in scorer_name:
                    mean_vals = -mean_vals
                processed['cv_scores'][scorer_name] = {
                    'mean': mean_vals.tolist(),
                    'std': cv_results[std_key].tolist() if std_key in cv_results else [],
                    'best_mean': float(-mean_vals.min() if 'neg_' in scorer_name else mean_vals.max()),
                    'best_std': float(cv_results[std_key][cv_results[mean_key].argmin() if 'neg_' in scorer_name else cv_results[mean_key].argmax()]) if std_key in cv_results else 0
                }

        return processed

    def evaluate_on_test(self, estimator, X_test: pd.DataFrame, y_test: pd.Series) -> Dict:
        """Evaluate best estimator on test set."""
        from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_absolute_percentage_error, r2_score

        y_pred = estimator.predict(X_test)

        # Remove NaN if any (e.g., from LSTM warmup)
        valid = ~np.isnan(y_pred)
        y_test_valid = y_test[valid]
        y_pred_valid = y_pred[valid]

        if len(y_pred_valid) == 0:
            return {'error': 'No valid predictions'}

        mae = mean_absolute_error(y_test_valid, y_pred_valid)
        rmse = np.sqrt(mean_squared_error(y_test_valid, y_pred_valid))
        mape = mean_absolute_percentage_error(y_test_valid, y_pred_valid)
        r2 = r2_score(y_test_valid, y_pred_valid)

        # Directional accuracy
        direction_true = np.sign(np.diff(y_test_valid, prepend=y_test_valid.iloc[0] if hasattr(y_test_valid, 'iloc') else y_test_valid[0]))
        direction_pred = np.sign(np.diff(y_pred_valid, prepend=y_pred_valid[0]))
        directional_acc = np.mean(direction_true == direction_pred)

        # Residual analysis
        residuals = y_test_valid - y_pred_valid
        residual_mean = np.mean(residuals)
        residual_std = np.std(residuals)

        # Ljung-Box test for autocorrelation (if statsmodels available)
        ljung_box_p = None
        try:
            from statsmodels.stats.diagnostic import acorr_ljungbox
            lb_result = acorr_ljungbox(residuals, lags=10, return_df=True)
            ljung_box_p = lb_result['lb_pvalue'].min()
        except ImportError:
            pass

        metrics = {
            'mae': mae,
            'rmse': rmse,
            'mape': mape,
            'r2': r2,
            'directional_accuracy': directional_acc,
            'residual_mean': residual_mean,
            'residual_std': residual_std,
            'ljung_box_pvalue': ljung_box_p,
            'n_valid_predictions': int(valid.sum()),
            'n_total': len(y_test)
        }

        # Prediction interval coverage if available
        if hasattr(estimator, 'predict_proba'):
            try:
                intervals = estimator.predict_proba(X_test[valid])
                coverage = np.mean((y_test_valid >= intervals[:, 0]) & (y_test_valid <= intervals[:, 1]))
                avg_width = np.mean(intervals[:, 1] - intervals[:, 0])
                metrics['interval_coverage'] = coverage
                metrics['interval_avg_width'] = avg_width
            except Exception as e:
                logger.warning(f"Could not compute interval metrics: {e}")

        return metrics


def tune_all_models(X: pd.DataFrame, y: pd.Series,
                    config_path: str = "config/settings.yaml") -> Dict[str, Any]:
    """Tune all enabled regression models."""
    with open(config_path) as f:
        config = yaml.safe_load(f)

    enabled_models = [m['name'] for m in config['regression']['models'] if m['enabled']]

    tuner = RegressionTuner(config_path)
    results = {}

    for model_name in enabled_models:
        logger.info(f"\n{'='*50}")
        logger.info(f"Tuning {model_name.upper()}")
        logger.info(f"{'='*50}")

        if model_name == 'lstm':
            best_estimator, cv_results = tuner.tune_lstm(X, y)
        else:
            best_estimator, cv_results = tuner.tune(model_name, X, y)

        results[model_name] = {
            'best_estimator': best_estimator,
            'cv_results': cv_results
        }

    return results


def select_best_model(results: Dict[str, Any],
                      config_path: str = "config/settings.yaml") -> Tuple[str, Any, Dict]:
    """
    Select best model based on:
    1. MAE (primary - lower is better)
    2. RMSE (secondary - lower is better)
    3. Directional accuracy (higher is better)
    """
    with open(config_path) as f:
        config = yaml.safe_load(f)

    primary = config['regression']['metrics']['primary']
    secondary = config['regression']['metrics']['secondary']

    best_model = None
    best_score = float('inf')
    best_estimator = None
    best_details = {}

    for model_name, result in results.items():
        cv_scores = result['cv_results']['cv_scores']

        primary_score = cv_scores.get(primary, {}).get('best_mean', float('inf'))
        rmse_score = cv_scores.get('rmse', {}).get('best_mean', float('inf'))
        directional_acc = cv_scores.get('directional_accuracy', {}).get('best_mean', 0)

        # Composite score (lower is better for MAE/RMSE, higher for directional)
        # Normalize and combine
        composite = (primary_score * 0.5 +
                     rmse_score * 0.3 +
                     (1 - directional_acc) * 0.2)

        logger.info(f"{model_name}: {primary}={primary_score:.4f}, "
                    f"rmse={rmse_score:.4f}, dir_acc={directional_acc:.4f}, "
                    f"composite={composite:.4f}")

        if composite < best_score:
            best_score = composite
            best_model = model_name
            best_estimator = result['best_estimator']
            best_details = {
                'primary_score': primary_score,
                'rmse': rmse_score,
                'directional_accuracy': directional_acc,
                'composite': composite,
                'cv_results': result['cv_results']
            }

    logger.info(f"\nBest model: {best_model} (composite score: {best_score:.4f})")
    return best_model, best_estimator, best_details


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    # Quick test with dummy data
    from sklearn.datasets import make_regression

    X, y = make_regression(n_samples=2000, n_features=20, noise=0.1)
    X = pd.DataFrame(X, columns=[f'feat_{i}' for i in range(20)])
    y = pd.Series(y)

    results = tune_all_models(X, y)
    best_name, best_est, details = select_best_model(results)

    print(f"\nBest model: {best_name}")
    print(f"Details: {details}")
