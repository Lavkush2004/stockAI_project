"""Tests for data splitter."""

import pytest
import pandas as pd
import numpy as np

from stockai.data.splitter import DataSplitter, chronological_split, SplitResult


class TestDataSplitter:
    """Tests for DataSplitter class."""

    def test_chronological_split_basic(self, sample_data):
        """Test basic chronological split."""
        splitter = DataSplitter()
        result = splitter.split(sample_data)

        assert isinstance(result, SplitResult)
        assert isinstance(result.train, pd.DataFrame)
        assert isinstance(result.val, pd.DataFrame)
        assert isinstance(result.test, pd.DataFrame)

        # Check total rows preserved (minus gaps)
        total = len(result.train) + len(result.val) + len(result.test)
        assert total <= len(sample_data)

    def test_chronological_order_preserved(self, sample_data):
        """Test that chronological order is preserved in splits."""
        splitter = DataSplitter()
        result = splitter.split(sample_data)

        # Train dates should be earliest
        assert result.train["Date"].max() < result.val["Date"].min()
        assert result.val["Date"].max() < result.test["Date"].min()

    def test_no_date_overlap(self, sample_data):
        """Test no date overlap between splits."""
        splitter = DataSplitter()
        result = splitter.split(sample_data)

        train_dates = set(result.train["Date"])
        val_dates = set(result.val["Date"])
        test_dates = set(result.test["Date"])

        assert len(train_dates & val_dates) == 0
        assert len(val_dates & test_dates) == 0
        assert len(train_dates & test_dates) == 0

    def test_split_ratios_approximate(self, sample_data):
        """Test split ratios are approximately correct."""
        splitter = DataSplitter()
        result = splitter.split(sample_data)

        n = len(sample_data)
        train_ratio = len(result.train) / n
        val_ratio = len(result.val) / n
        test_ratio = len(result.test) / n

        # Allow 5% tolerance due to integer rounding
        assert abs(train_ratio - 0.72) < 0.05  # 0.8 * 0.9 = 0.72
        assert abs(val_ratio - 0.08) < 0.05    # 0.8 * 0.1 = 0.08
        assert abs(test_ratio - 0.20) < 0.05

    def test_gap_days(self, sample_data):
        """Test gap_days parameter creates gaps."""
        splitter = DataSplitter()
        result_no_gap = splitter.split(sample_data, gap_days=0)
        result_gap = splitter.split(sample_data, gap_days=5)

        # With gap, train should be smaller
        assert len(result_gap.train) < len(result_no_gap.train)
        assert len(result_gap.val) < len(result_no_gap.val)

    def test_unsorted_data_gets_sorted(self, sample_data):
        """Test unsorted data gets sorted before split."""
        # Shuffle data
        shuffled = sample_data.sample(frac=1, random_state=42).reset_index(drop=True)

        splitter = DataSplitter()
        result = splitter.split(shuffled)

        # Should still be chronologically split
        assert result.train["Date"].max() < result.val["Date"].min()

    def test_custom_ratios(self, sample_data):
        """Test custom split ratios."""
        result = chronological_split(
            sample_data,
            train_ratio=0.7,
            val_ratio=0.15,
            test_ratio=0.15,
        )

        n = len(sample_data)
        assert abs(len(result.train) / n - 0.7) < 0.05
        assert abs(len(result.test) / n - 0.15) < 0.05


class TestSplitterEdgeCases:
    """Edge case tests for splitter."""

    def test_small_dataset(self):
        """Test split with small dataset."""
        n = 30
        dates = pd.date_range("2018-01-01", periods=n, freq="D")
        df = pd.DataFrame({
            "Date": dates,
            "Close_df": np.random.randn(n).cumsum() + 3000,
            "Target_Class": np.random.choice(["HOLD", "BUY", "SELL"], n),
            "Target_Price": np.random.randn(n).cumsum() + 3000,
        })

        splitter = DataSplitter()
        result = splitter.split(df)

        # Should still produce splits
        assert len(result.train) > 0
        assert len(result.test) > 0

    def test_single_class_data(self):
        """Test split with single target class."""
        n = 100
        dates = pd.date_range("2018-01-01", periods=n, freq="D")
        df = pd.DataFrame({
            "Date": dates,
            "Close_df": np.random.randn(n).cumsum() + 3000,
            "Target_Class": ["HOLD"] * n,
            "Target_Price": np.random.randn(n).cumsum() + 3000,
        })

        splitter = DataSplitter()
        result = splitter.split(df)
        assert len(result.train) > 0