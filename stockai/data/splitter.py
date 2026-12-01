"""Chronological data splitting for time series."""

import logging
from dataclasses import dataclass
from typing import Optional

import pandas as pd

from stockai.config import get_settings

logger = logging.getLogger(__name__)


@dataclass
class SplitResult:
    """Container for train/validation/test splits."""
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    train_dates: tuple
    val_dates: tuple
    test_dates: tuple


class DataSplitter:
    """Chronological train/validation/test splitter for time series data."""

    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize DataSplitter.

        Args:
            config_path: Optional path to config file.
        """
        self.settings = get_settings() if config_path is None else None

    def split(
        self,
        df: pd.DataFrame,
        train_ratio: Optional[float] = None,
        val_ratio: Optional[float] = None,
        test_ratio: Optional[float] = None,
        gap_days: Optional[int] = None,
    ) -> SplitResult:
        """
        Perform chronological split.

        Args:
            df: Input DataFrame with date column.
            train_ratio: Training data ratio (default from settings).
            val_ratio: Validation data ratio from train (default from settings).
            test_ratio: Test data ratio (default from settings).
            gap_days: Gap days between splits (default from settings).

        Returns:
            SplitResult with train, val, test DataFrames and date ranges.
        """
        s = self.settings.split

        train_ratio = train_ratio or s.train_ratio
        val_ratio = val_ratio or s.val_ratio
        test_ratio = test_ratio or s.test_ratio
        gap_days = gap_days or s.gap_days

        date_col = self.settings.data.date_column

        # Verify chronological order
        if not df[date_col].is_monotonic_increasing:
            logger.warning("Data not chronologically sorted, sorting now")
            df = df.sort_values(date_col).reset_index(drop=True)

        n = len(df)
        test_size = int(n * test_ratio)
        train_val_size = n - test_size

        # Test set: latest data
        test_start_idx = train_val_size + gap_days
        test_df = df.iloc[test_start_idx:].copy()

        # Train+Val: earliest data
        train_val_df = df.iloc[:train_val_size].copy()

        # Validation from end of train_val
        val_size = int(train_val_size * val_ratio)
        train_size = train_val_size - val_size - gap_days

        train_df = train_val_df.iloc[:train_size].copy()
        val_start_idx = train_size + gap_days
        val_end_idx = val_start_idx + max(0, val_size - gap_days)
        val_df = train_val_df.iloc[val_start_idx:val_end_idx].copy()

        # Record date ranges
        train_dates = (train_df[date_col].min(), train_df[date_col].max())
        val_dates = (val_df[date_col].min(), val_df[date_col].max())
        test_dates = (test_df[date_col].min(), test_df[date_col].max())

        logger.info(
            f"Split complete: "
            f"train={len(train_df)} ({train_dates[0].date()} to {train_dates[1].date()}), "
            f"val={len(val_df)} ({val_dates[0].date()} to {val_dates[1].date()}), "
            f"test={len(test_df)} ({test_dates[0].date()} to {test_dates[1].date()})"
        )

        # Verify no overlap
        assert train_dates[1] < val_dates[0], "Train/val date overlap!"
        assert val_dates[1] < test_dates[0], "Val/test date overlap!"

        return SplitResult(
            train=train_df,
            val=val_df,
            test=test_df,
            train_dates=train_dates,
            val_dates=val_dates,
            test_dates=test_dates,
        )


def chronological_split(
    df: pd.DataFrame,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.2,
    date_column: str = "Date",
    gap_days: int = 0,
) -> SplitResult:
    """
    Convenience function for chronological split.

    Args:
        df: Input DataFrame.
        train_ratio: Training ratio.
        val_ratio: Validation ratio (from train).
        test_ratio: Test ratio.
        date_column: Name of date column.
        gap_days: Gap between splits.

    Returns:
        SplitResult with train, val, test DataFrames.
    """
    splitter = DataSplitter()
    # Override settings temporarily
    original_test = splitter.settings.split.test_ratio
    original_val = splitter.settings.split.val_ratio
    original_train = splitter.settings.split.train_ratio
    original_gap = splitter.settings.split.gap_days

    splitter.settings.split.train_ratio = train_ratio
    splitter.settings.split.val_ratio = val_ratio
    splitter.settings.split.test_ratio = test_ratio
    splitter.settings.split.gap_days = gap_days

    result = splitter.split(df)

    # Restore
    splitter.settings.split.train_ratio = original_train
    splitter.settings.split.val_ratio = original_val
    splitter.settings.split.test_ratio = original_test
    splitter.settings.split.gap_days = original_gap

    return result
