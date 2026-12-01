"""
Regression Models
XGBoost, LSTM, Linear regressors with intervals.
"""

from models.regression.xgboost_reg import XGBoostRegressor, create_xgboost_regressor
from models.regression.linear_reg import LinearRegressor, create_linear_regressor
from models.regression.tuning import (
    RegressionTuner,
    tune_all_models,
    select_best_model,
    REGRESSION_SCORERS,
)
from models.regression.intervals import (
    BaseIntervalMethod,
    ConformalIntervals,
    BootstrapIntervals,
    QuantileIntervals,
    ResidualIntervals,
    create_interval_method,
    evaluate_intervals,
)

# LSTM is NOT imported at module level to avoid TensorFlow segfault
# Use get_lstm_regressor() to lazily load LSTM when needed
def get_lstm_regressor():
    """Lazy import of LSTM to avoid TensorFlow segfault on import."""
    try:
        from models.regression._lstm_reg import LSTMRegressor, create_lstm_regressor
        return LSTMRegressor, create_lstm_regressor
    except (ImportError, RuntimeError):
        return None, None

# Do NOT expose LSTM at module level - it must be explicitly requested
# LSTMRegressor, create_lstm_regressor = get_lstm_regressor()  # NOT called at import time

__all__ = [
    # Models
    "XGBoostRegressor",
    "create_xgboost_regressor",
    "LinearRegressor",
    "create_linear_regressor",
    # Tuning
    "RegressionTuner",
    "tune_all_models",
    "select_best_model",
    "REGRESSION_SCORERS",
    # Intervals
    "BaseIntervalMethod",
    "ConformalIntervals",
    "BootstrapIntervals",
    "QuantileIntervals",
    "ResidualIntervals",
    "create_interval_method",
    "evaluate_intervals",
    # Utilities
    "get_lstm_regressor",
]

__version__ = "1.0.0"