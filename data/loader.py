"""
Data Loading Module
Handles loading and initial validation of the stock data.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple, Optional
import yaml
import logging

logger = logging.getLogger(__name__)


class DataLoader:
    """Load and validate stock market data."""

    def __init__(self, config_path: str = "config/settings.yaml"):
        with open(config_path) as f:
            self.config = yaml.safe_load(f)

        self.data_config = self.config['data']
        self.date_col = self.data_config['date_column']
        self.target_class_col = self.data_config['target_class_column']
        self.target_price_col = self.data_config['target_price_column']
        self.target_return_col = self.data_config['target_return_column']

    def load(self, path: Optional[str] = None) -> pd.DataFrame:
        """Load CSV data with validation."""
        path = path or self.data_config['path']
        path = Path(path)

        if not path.exists():
            raise FileNotFoundError(f"Data file not found: {path}")

        logger.info(f"Loading data from {path}")

        df = pd.read_csv(
            path,
            parse_dates=[self.date_col],
            encoding=self.data_config.get('encoding', 'utf-8')
        )

        logger.info(f"Loaded {len(df)} rows, {len(df.columns)} columns")
        logger.info(f"Date range: {df[self.date_col].min()} to {df[self.date_col].max()}")

        return df

    def validate(self, df: pd.DataFrame) -> dict:
        """Run validation checks on loaded data."""
        checks = {}

        # Null checks
        null_counts = df.isnull().sum()
        checks['null_counts'] = null_counts[null_counts > 0].to_dict()
        checks['has_nulls'] = len(checks['null_counts']) > 0

        # Infinite checks
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        inf_counts = {}
        for col in numeric_cols:
            inf_count = np.sum(~np.isfinite(df[col]))
            if inf_count > 0:
                inf_counts[col] = int(inf_count)
        checks['infinite_counts'] = inf_counts
        checks['has_infinite'] = len(inf_counts) > 0

        # Duplicate dates
        dup_dates = df[self.date_col].duplicated().sum()
        checks['duplicate_dates'] = int(dup_dates)
        checks['has_duplicate_dates'] = dup_dates > 0

        # Chronological order
        checks['is_chronological'] = df[self.date_col].is_monotonic_increasing

        # Target validation
        valid_classes = {'HOLD', 'BUY', 'SELL'}
        actual_classes = set(df[self.target_class_col].unique())
        checks['target_classes'] = list(actual_classes)
        checks['invalid_target_classes'] = list(actual_classes - valid_classes)
        checks['target_classes_valid'] = len(checks['invalid_target_classes']) == 0

        # Class distribution
        class_counts = df[self.target_class_col].value_counts()
        checks['class_distribution'] = class_counts.to_dict()
        checks['min_class_count'] = int(class_counts.min())
        checks['class_imbalance_ratio'] = float(class_counts.max() / class_counts.min())

        # Sufficient data
        checks['sufficient_rows'] = len(df) >= 100

        # Log results
        for key, value in checks.items():
            if isinstance(value, (bool, int, float)):
                status = "PASS" if (value if key != 'has_nulls' and key != 'has_infinite' and key != 'has_duplicate_dates' else not value) else "FAIL"
                logger.info(f"Validation {key}: {status} ({value})")

        return checks

    def validate_or_raise(self, df: pd.DataFrame) -> pd.DataFrame:
        """Validate and raise exception if critical checks fail."""
        checks = self.validate(df)

        critical_failures = []
        if checks['has_nulls']:
            critical_failures.append(f"Null values found: {checks['null_counts']}")
        if checks['has_infinite']:
            critical_failures.append(f"Infinite values found: {checks['infinite_counts']}")
        if checks['has_duplicate_dates']:
            critical_failures.append(f"Duplicate dates: {checks['duplicate_dates']}")
        if not checks['is_chronological']:
            critical_failures.append("Data not in chronological order")
        if not checks['target_classes_valid']:
            critical_failures.append(f"Invalid target classes: {checks['invalid_target_classes']}")
        if not checks['sufficient_rows']:
            critical_failures.append(f"Insufficient data: {len(df)} rows")

        if critical_failures:
            raise ValueError("Data validation failed:\n" + "\n".join(critical_failures))

        logger.info("All critical validation checks passed")
        return df


def load_and_validate(config_path: str = "config/settings.yaml",
                      data_path: Optional[str] = None) -> Tuple[pd.DataFrame, dict]:
    """Convenience function to load and validate data."""
    loader = DataLoader(config_path)
    df = loader.load(data_path)
    checks = loader.validate(df)
    return df, checks


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    df, checks = load_and_validate()
    print(f"Loaded {len(df)} rows")
    print(f"Validation: {checks}")
