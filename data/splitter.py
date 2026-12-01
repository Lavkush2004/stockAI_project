"""
Chronological Data Splitter
Implements time-series aware train/validation/test splits.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple, Dict, Optional
import yaml
import logging

logger = logging.getLogger(__name__)


class ChronologicalSplitter:
    """Split time series data chronologically with no look-ahead bias."""

    def __init__(self, config_path: str = "config/settings.yaml"):
        with open(config_path) as f:
            self.config = yaml.safe_load(f)

        self.split_config = self.config['split']
        self.date_col = self.config['data']['date_column']
        self.train_ratio = self.split_config['train_ratio']
        self.val_ratio = self.split_config['val_ratio']
        self.test_ratio = self.split_config['test_ratio']
        self.chronological = self.split_config['chronological']
        self.gap_days = self.split_config.get('gap_days', 0)

        # Validate ratios sum to 1
        total = self.train_ratio + self.val_ratio + self.test_ratio
        if not np.isclose(total, 1.0):
            raise ValueError(f"Split ratios must sum to 1.0, got {total}")

    def split(self, df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
        """
        Split data chronologically.

        Returns:
            Dict with keys: 'train', 'val', 'test'
        """
        if not self.chronological:
            raise ValueError("Only chronological splits supported for time series")

        # Ensure sorted by date
        df = df.sort_values(self.date_col).reset_index(drop=True)

        n = len(df)
        train_end = int(n * self.train_ratio)
        val_end = train_end + int(n * self.val_ratio)

        # Apply gap if specified
        gap = pd.Timedelta(days=self.gap_days)

        train_df = df.iloc[:train_end].copy()
        val_df = df.iloc[train_end:val_end].copy()
        test_df = df.iloc[val_end:].copy()

        # Verify no date overlap
        train_max = train_df[self.date_col].max()
        val_min = val_df[self.date_col].min()
        val_max = val_df[self.date_col].max()
        test_min = test_df[self.date_col].min()

        if train_max >= val_min - gap:
            logger.warning(f"Train/Val overlap: train_max={train_max}, val_min={val_min}")
        if val_max >= test_min - gap:
            logger.warning(f"Val/Test overlap: val_max={val_max}, test_min={test_min}")

        # Log split info
        logger.info(f"Split sizes - Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")
        logger.info(f"Train date range: {train_df[self.date_col].min()} to {train_max}")
        logger.info(f"Val date range: {val_min} to {val_max}")
        logger.info(f"Test date range: {test_min} to {test_df[self.date_col].max()}")

        return {
            'train': train_df,
            'val': val_df,
            'test': test_df,
            'split_info': {
                'train_size': len(train_df),
                'val_size': len(val_df),
                'test_size': len(test_df),
                'train_date_range': (train_df[self.date_col].min(), train_max),
                'val_date_range': (val_min, val_max),
                'test_date_range': (test_min, test_df[self.date_col].max()),
                'ratios': {
                    'train': self.train_ratio,
                    'val': self.val_ratio,
                    'test': self.test_ratio
                }
            }
        }

    def get_split_dates(self, df: pd.DataFrame) -> Dict[str, pd.Timestamp]:
        """Get the split boundary dates."""
        df = df.sort_values(self.date_col).reset_index(drop=True)
        n = len(df)
        train_end = int(n * self.train_ratio)
        val_end = train_end + int(n * self.val_ratio)

        return {
            'train_end': df.iloc[train_end - 1][self.date_col],
            'val_start': df.iloc[train_end][self.date_col],
            'val_end': df.iloc[val_end - 1][self.date_col],
            'test_start': df.iloc[val_end][self.date_col]
        }


class TimeSeriesSplitter:
    """Generate time series cross-validation splits."""

    def __init__(self, n_splits: int = 5, gap: int = 0, max_train_size: Optional[int] = None):
        self.n_splits = n_splits
        self.gap = gap
        self.max_train_size = max_train_size

    def split(self, X: pd.DataFrame, y: Optional[pd.Series] = None,
              date_col: str = 'Date') -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate train/test indices for time series CV.

        Yields:
            (train_indices, test_indices)
        """
        n_samples = len(X)
        indices = np.arange(n_samples)

        # Calculate test size for each split
        test_size = n_samples // (self.n_splits + 1)

        for i in range(self.n_splits):
            test_start = (i + 1) * test_size
            test_end = min(test_start + test_size, n_samples)

            train_end = test_start - self.gap
            if self.max_train_size:
                train_start = max(0, train_end - self.max_train_size)
            else:
                train_start = 0

            train_idx = indices[train_start:train_end]
            test_idx = indices[test_start:test_end]

            if len(train_idx) > 0 and len(test_idx) > 0:
                yield train_idx, test_idx

    def get_n_splits(self) -> int:
        return self.n_splits


def create_cv_splitter(config_path: str = "config/settings.yaml") -> TimeSeriesSplitter:
    """Create CV splitter from config."""
    with open(config_path) as f:
        config = yaml.safe_load(f)

    cv_config = config['classification']['cv']
    return TimeSeriesSplitter(
        n_splits=cv_config['n_splits'],
        gap=cv_config.get('gap', 0)
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    # Test with dummy data
    dates = pd.date_range('2018-01-01', periods=1000, freq='B')
    df = pd.DataFrame({'Date': dates, 'value': np.random.randn(1000)})

    splitter = ChronologicalSplitter()
    splits = splitter.split(df)

    print(f"Train: {len(splits['train'])}, Val: {len(splits['val'])}, Test: {len(splits['test'])}")
    print(f"Train range: {splits['split_info']['train_date_range']}")
    print(f"Val range: {splits['split_info']['val_date_range']}")
    print(f"Test range: {splits['split_info']['test_date_range']}")