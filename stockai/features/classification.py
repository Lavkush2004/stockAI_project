"""Classification feature engineering for stockAI."""

import logging
from typing import Optional

import pandas as pd

from stockai.config import get_settings

logger = logging.getLogger(__name__)


# Full feature list from config (24 features)
CLASSIFICATION_FEATURES_FULL = [
    # Technical indicators
    "RSI", "MACD", "MACD_Signal",
    "BB_Upper", "BB_Middle", "BB_Lower",
    # Momentum
    "Daily_Return", "Open_Close_Diff", "High_Low_Diff",
    # Trend
    "MA_10", "MA_20", "MA_50",
    "Close_Lag_1", "Close_Lag_5", "Close_Lag_10", "Close_Lag_20",
    # Volume
    "Volume_Change", "Volume_MA",
    # Market context
    "NIFTY_Return", "NIFTY_Volatility",
    "SP500", "NASDAQ", "VIX", "CRUDE_OIL"
]

# Reduced feature set (8 features) - non-redundant, high value
CLASSIFICATION_FEATURES_REDUCED = [
    "RSI", "MACD",
    "Daily_Return", "High_Low_Diff",
    "Volume_MA",
    "NIFTY_Return", "NIFTY_Volatility", "VIX"
]

# Target column
CLASSIFICATION_TARGET = "Target_Class"


class ClassificationFeatureEngineer:
    """Feature engineering for classification models."""

    def __init__(self, use_reduced: bool = True, config_path: Optional[str] = None):
        """
        Initialize ClassificationFeatureEngineer.

        Args:
            use_reduced: If True, use reduced feature set (8 features).
                        If False, use full feature set (24 features).
            config_path: Optional path to config file.
        """
        self.settings = get_settings() if config_path is None else None
        self.use_reduced = use_reduced
        self.feature_names = CLASSIFICATION_FEATURES_REDUCED if use_reduced else CLASSIFICATION_FEATURES_FULL
        self._fitted = False

    def fit(self, df: pd.DataFrame) -> "ClassificationFeatureEngineer":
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
        target = self.settings.data.target_class_column
        if target in self.feature_names:
            raise ValueError(f"Target column '{target}' found in features!")

        self._fitted = True
        logger.info(f"ClassificationFeatureEngineer fitted with {len(self.feature_names)} features")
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
        target_col = self.settings.data.target_class_column
        if target_col not in df.columns:
            raise ValueError(f"Target column '{target_col}' not found")
        return df[target_col].copy()

    def get_feature_names(self) -> list[str]:
        """Get list of feature names."""
        return self.feature_names.copy()


def get_classification_features(use_reduced: bool = True) -> list[str]:
    """
    Get classification feature list.

    Args:
        use_reduced: If True, return reduced set (8 features).

    Returns:
        List of feature column names.
    """
    return CLASSIFICATION_FEATURES_REDUCED.copy() if use_reduced else CLASSIFICATION_FEATURES_FULL.copy()


# Import numpy for inf check
import numpy as np
