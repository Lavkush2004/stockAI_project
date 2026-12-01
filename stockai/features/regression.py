"""Regression feature engineering for stockAI."""

import logging
from typing import Optional

import pandas as pd

from stockai.config import get_settings

logger = logging.getLogger(__name__)


# Full feature list from config (31 features = 24 classification + 7 extra)
REGRESSION_FEATURES_FULL = [
    # All classification features
    "RSI", "MACD", "MACD_Signal",
    "BB_Upper", "BB_Middle", "BB_Lower",
    "Daily_Return", "Open_Close_Diff", "High_Low_Diff",
    "MA_10", "MA_20", "MA_50",
    "Close_Lag_1", "Close_Lag_5", "Close_Lag_10", "Close_Lag_20",
    "Volume_Change", "Volume_MA",
    "NIFTY_Return", "NIFTY_Volatility",
    "SP500", "NASDAQ", "VIX", "CRUDE_OIL",
    # Additional price-level features
    "Open_df", "High_df", "Low_df", "Close_df", "Adj Close",
    "NIFTY_Close", "SENSEX"
]

# Reduced feature set (13 features) - non-redundant, high value
REGRESSION_FEATURES_REDUCED = [
    "Close_df",
    "RSI", "MACD",
    "MA_20",
    "Daily_Return", "High_Low_Diff",
    "Volume_MA",
    "Close_Lag_1", "Close_Lag_5",
    "NIFTY_Return", "NIFTY_Close", "SP500", "VIX"
]

# Target column
REGRESSION_TARGET = "Target_Price"


class RegressionFeatureEngineer:
    """Feature engineering for regression models."""

    def __init__(self, use_reduced: bool = True, config_path: Optional[str] = None):
        """
        Initialize RegressionFeatureEngineer.

        Args:
            use_reduced: If True, use reduced feature set (13 features).
                        If False, use full feature set (31 features).
            config_path: Optional path to config file.
        """
        self.settings = get_settings() if config_path is None else None
        self.use_reduced = use_reduced
        self.feature_names = REGRESSION_FEATURES_REDUCED if use_reduced else REGRESSION_FEATURES_FULL
        self._fitted = False

    def fit(self, df: pd.DataFrame) -> "RegressionFeatureEngineer":
        """
        Fit feature engineer (validate features exist).

        Args:
            df: Training DataFrame.

        Returns:
            Self for chaining.
        """
        missing = [f for f in self.feature_names if f not in df.columns]
        if missing:
            raise ValueError(f"Missing features in data: {missing}")

        # Verify target not in features
        target = self.settings.data.target_price_column
        if target in self.feature_names:
            raise ValueError(f"Target column '{target}' found in features!")

        # Also verify Target_Class not in features
        target_class = self.settings.data.target_class_column
        if target_class in self.feature_names:
            raise ValueError(f"Target class column '{target_class}' found in features!")

        self._fitted = True
        logger.info(f"RegressionFeatureEngineer fitted with {len(self.feature_names)} features")
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Transform DataFrame to feature matrix.

        Args:
            df: Input DataFrame.

        Returns:
            DataFrame with only feature columns.
        """
        if not self._fitted:
            self.fit(df)

        missing = [f for f in self.feature_names if f not in df.columns]
        if missing:
            raise ValueError(f"Missing features in transform: {missing}")

        X = df[self.feature_names].copy()

        # Check for NaN/Inf
        if X.isnull().any().any():
            logger.warning("NaN values found in features")
        if np.isinf(X.select_dtypes(include=[np.number])).any().any():
            logger.warning("Infinite values found in features")

        return X

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fit and transform in one step."""
        return self.fit(df).transform(df)

    def get_target(self, df: pd.DataFrame) -> pd.Series:
        """
        Extract target variable.

        Args:
            df: Input DataFrame.

        Returns:
            Target Series.
        """
        target_col = self.settings.data.target_price_column
        if target_col not in df.columns:
            raise ValueError(f"Target column '{target_col}' not found")
        return df[target_col].copy()

    def get_feature_names(self) -> list[str]:
        """Get list of feature names."""
        return self.feature_names.copy()


def get_regression_features(use_reduced: bool = True) -> list[str]:
    """
    Get regression feature list.

    Args:
        use_reduced: If True, return reduced set (13 features).

    Returns:
        List of feature column names.
    """
    return REGRESSION_FEATURES_REDUCED.copy() if use_reduced else REGRESSION_FEATURES_FULL.copy()


# Import numpy for inf check
import numpy as np
