"""
Classification Feature Engineering
Prepares features for the classification task (HOLD/BUY/SELL prediction).
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import List, Tuple, Optional
import yaml
import logging

logger = logging.getLogger(__name__)


class ClassificationFeatureEngineer:
    """Engineer features for classification model."""

    def __init__(self, config_path: str = "config/settings.yaml",
                 feature_config_path: str = "config/feature_config.yaml"):
        with open(config_path) as f:
            self.config = yaml.safe_load(f)

        with open(feature_config_path) as f:
            self.feature_config = yaml.safe_load(f)

        self.feature_list = self.feature_config['classification_features']
        self.target_col = self.config['data']['target_class_column']
        self.date_col = self.config['data']['date_column']

        # Verify all features exist in feature registry
        registry_features = [f for f in self.feature_config['features']
                             if self.feature_config['features'][f].get('classification', False)]
        missing = set(self.feature_list) - set(registry_features)
        if missing:
            logger.warning(f"Features not in registry: {missing}")

    def prepare(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Prepare features and target for classification.

        Returns:
            X: Feature DataFrame
            y: Target Series (encoded as 0, 1, 2 for HOLD, BUY, SELL)
        """
        # Ensure sorted by date
        df = df.sort_values(self.date_col).reset_index(drop=True)

        # Check feature availability
        missing_features = [f for f in self.feature_list if f not in df.columns]
        if missing_features:
            raise ValueError(f"Missing features in data: {missing_features}")

        # Extract features
        X = df[self.feature_list].copy()

        # Extract and encode target
        target_map = {'HOLD': 0, 'BUY': 1, 'SELL': 2}
        y = df[self.target_col].map(target_map)

        # Check for NaN in target
        if y.isnull().any():
            nan_count = y.isnull().sum()
            logger.warning(f"Target has {nan_count} NaN values, dropping rows")
            valid_idx = y.notna()
            X = X[valid_idx]
            y = y[valid_idx]

        # Check for NaN in features
        if X.isnull().any().any():
            nan_cols = X.columns[X.isnull().any()].tolist()
            logger.warning(f"Features with NaN: {nan_cols}")
            # Forward fill for time series, then backward fill
            X = X.ffill().bfill()

        # Verify no infinite values
        if not np.isfinite(X.select_dtypes(include=[np.number])).all().all():
            logger.warning("Infinite values detected in features, replacing")
            X = X.replace([np.inf, -np.inf], np.nan).ffill().bfill()

        logger.info(f"Prepared classification data: X={X.shape}, y={y.shape}")
        logger.info(f"Target distribution: {y.value_counts().to_dict()}")

        return X, y

    def get_feature_names(self) -> List[str]:
        """Get list of feature names in order."""
        return self.feature_list.copy()

    def get_feature_metadata(self) -> dict:
        """Get metadata for all features."""
        metadata = {}
        for feat in self.feature_list:
            if feat in self.feature_config['features']:
                details = self.feature_config['features'][feat].copy()
                details.setdefault('type', 'feature')
                details.setdefault('description', f"Feature {feat}")
                metadata[feat] = details
        return metadata


class RegressionFeatureEngineer:
    """Engineer features for regression model."""

    def __init__(self, config_path: str = "config/settings.yaml",
                 feature_config_path: str = "config/feature_config.yaml"):
        with open(config_path) as f:
            self.config = yaml.safe_load(f)

        with open(feature_config_path) as f:
            self.feature_config = yaml.safe_load(f)

        self.feature_list = self.feature_config['regression_features']
        self.target_col = self.config['data']['target_price_column']
        self.date_col = self.config['data']['date_column']

    def prepare(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Prepare features and target for regression.

        Returns:
            X: Feature DataFrame
            y: Target Series (continuous price)
        """
        df = df.sort_values(self.date_col).reset_index(drop=True)

        missing_features = [f for f in self.feature_list if f not in df.columns]
        if missing_features:
            raise ValueError(f"Missing features in data: {missing_features}")

        X = df[self.feature_list].copy()
        y = df[self.target_col].copy()

        # Check for NaN
        if y.isnull().any():
            nan_count = y.isnull().sum()
            logger.warning(f"Target has {nan_count} NaN values, dropping rows")
            valid_idx = y.notna()
            X = X[valid_idx]
            y = y[valid_idx]

        if X.isnull().any().any():
            nan_cols = X.columns[X.isnull().any()].tolist()
            logger.warning(f"Features with NaN: {nan_cols}")
            X = X.ffill().bfill()

        if not np.isfinite(X.select_dtypes(include=[np.number])).all().all():
            logger.warning("Infinite values detected in features, replacing")
            X = X.replace([np.inf, -np.inf], np.nan).ffill().bfill()

        logger.info(f"Prepared regression data: X={X.shape}, y={y.shape}")
        logger.info(f"Target stats: mean={y.mean():.2f}, std={y.std():.2f}")

        return X, y

    def get_feature_names(self) -> List[str]:
        return self.feature_list.copy()

    def get_feature_metadata(self) -> dict:
        metadata = {}
        for feat in self.feature_list:
            if feat in self.feature_config['features']:
                metadata[feat] = self.feature_config['features'][feat]
        return metadata


def create_feature_engineers(config_path: str = "config/settings.yaml",
                             feature_config_path: str = "config/feature_config.yaml"
                             ) -> Tuple[ClassificationFeatureEngineer, RegressionFeatureEngineer]:
    """Factory function to create both feature engineers."""
    cls_engineer = ClassificationFeatureEngineer(config_path, feature_config_path)
    reg_engineer = RegressionFeatureEngineer(config_path, feature_config_path)
    return cls_engineer, reg_engineer


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    # Test with dummy data
    from data.loader import load_and_validate

    df, _ = load_and_validate()

    cls_engineer, reg_engineer = create_feature_engineers()

    X_cls, y_cls = cls_engineer.prepare(df)
    X_reg, y_reg = reg_engineer.prepare(df)

    print(f"Classification: X={X_cls.shape}, y={y_cls.shape}")
    print(f"Regression: X={X_reg.shape}, y={y_reg.shape}")
    print(f"Classification features: {len(cls_engineer.get_feature_names())}")
    print(f"Regression features: {len(reg_engineer.get_feature_names())}")
