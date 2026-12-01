"""
Tests for Data Loader
"""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import tempfile
import yaml

# Add project root to path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.loader import DataLoader, load_and_validate


class TestDataLoader:
    """Test data loading and validation."""

    @pytest.fixture
    def sample_data(self):
        """Create sample data matching the expected schema."""
        n = 100
        dates = pd.date_range('2018-01-01', periods=n, freq='B')

        data = {
            'Date': dates,
            'Open_df': np.random.uniform(100, 200, n),
            'High_df': np.random.uniform(100, 200, n),
            'Low_df': np.random.uniform(100, 200, n),
            'Close_df': np.random.uniform(100, 200, n),
            'Volume_df': np.random.randint(100000, 1000000, n),
            'Daily_Return': np.random.randn(n) * 0.02,
            'Open_Close_Diff': np.random.randn(n) * 5,
            'High_Low_Diff': np.random.uniform(1, 10, n),
            'MA_10': np.random.uniform(100, 200, n),
            'MA_20': np.random.uniform(100, 200, n),
            'MA_50': np.random.uniform(100, 200, n),
            'RSI': np.random.uniform(0, 100, n),
            'MACD': np.random.randn(n),
            'MACD_Signal': np.random.randn(n),
            'BB_Upper': np.random.uniform(100, 200, n),
            'BB_Middle': np.random.uniform(100, 200, n),
            'BB_Lower': np.random.uniform(100, 200, n),
            'Volume_Change': np.random.randn(n) * 0.5,
            'Volume_MA': np.random.randint(100000, 1000000, n),
            'Close_Lag_1': np.random.uniform(100, 200, n),
            'Close_Lag_5': np.random.uniform(100, 200, n),
            'Close_Lag_10': np.random.uniform(100, 200, n),
            'Close_Lag_20': np.random.uniform(100, 200, n),
            'NIFTY_Close': np.random.uniform(10000, 11000, n),
            'NIFTY_Return': np.random.randn(n) * 0.01,
            'NIFTY_Volatility': np.random.uniform(0.5, 2, n),
            'Target_Price': np.random.uniform(100, 200, n),
            'Target_Return': np.random.randn(n) * 0.02,
            'Target_Class': np.random.choice(['HOLD', 'BUY', 'SELL'], n, p=[0.6, 0.2, 0.2]),
            'Adj Close': np.random.uniform(100, 200, n),
            'SP500': np.random.uniform(2500, 3000, n),
            'NASDAQ': np.random.uniform(7000, 8000, n),
            'NIFTY50': np.random.uniform(10000, 11000, n),
            'SENSEX': np.random.uniform(33000, 35000, n),
            'VIX': np.random.uniform(10, 30, n),
            'CRUDE_OIL': np.random.uniform(50, 80, n),
            'GOLD': np.random.uniform(1200, 1400, n),
        }

        # Ensure High >= Low, High >= Open/Close, Low <= Open/Close
        for i in range(n):
            o, h, l, c = data['Open_df'][i], data['High_df'][i], data['Low_df'][i], data['Close_df'][i]
            data['High_df'][i] = max(o, h, l, c)
            data['Low_df'][i] = min(o, h, l, c)

        return pd.DataFrame(data)

    @pytest.fixture
    def config(self, sample_data):
        """Create temporary config and data file."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)
            data_path = tmpdir / "test_data.csv"
            sample_data.to_csv(data_path, index=False)

            config = {
                'data': {
                    'path': str(data_path),
                    'date_column': 'Date',
                    'target_class_column': 'Target_Class',
                    'target_price_column': 'Target_Price',
                    'target_return_column': 'Target_Return',
                    'encoding': 'utf-8',
                    'parse_dates': True
                }
            }
            config_path = tmpdir / "config.yaml"
            with open(config_path, 'w') as f:
                yaml.dump(config, f)

            yield str(config_path), str(data_path)

    def test_load_data(self, config):
        """Test loading data from CSV."""
        config_path, data_path = config
        loader = DataLoader(config_path)
        df = loader.load(data_path)

        assert len(df) == 100
        assert 'Date' in df.columns
        assert pd.api.types.is_datetime64_any_dtype(df['Date'])
        assert df['Date'].is_monotonic_increasing

    def test_validate_good_data(self, config):
        """Test validation passes for good data."""
        config_path, data_path = config
        loader = DataLoader(config_path)
        df = loader.load(data_path)
        checks = loader.validate(df)

        assert checks['has_nulls'] == False
        assert checks['has_infinite'] == False
        assert checks['has_duplicate_dates'] == False
        assert checks['is_chronological'] == True
        assert checks['target_classes_valid'] == True
        assert checks['sufficient_rows'] == True

    def test_validate_detects_nulls(self, config):
        """Test validation detects null values."""
        config_path, data_path = config
        loader = DataLoader(config_path)
        df = loader.load(data_path)

        # Introduce nulls
        df.loc[0, 'RSI'] = np.nan
        checks = loader.validate(df)

        assert checks['has_nulls'] == True
        assert 'RSI' in checks['null_counts']

    def test_validate_detects_infinite(self, config):
        """Test validation detects infinite values."""
        config_path, data_path = config
        loader = DataLoader(config_path)
        df = loader.load(data_path)

        # Introduce infinite
        df.loc[0, 'RSI'] = np.inf
        checks = loader.validate(df)

        assert checks['has_infinite'] == True
        assert 'RSI' in checks['infinite_counts']

    def test_validate_detects_duplicate_dates(self, config):
        """Test validation detects duplicate dates."""
        config_path, data_path = config
        loader = DataLoader(config_path)
        df = loader.load(data_path)

        # Duplicate first row
        df = pd.concat([df, df.iloc[[0]]], ignore_index=True)
        checks = loader.validate(df)

        assert checks['has_duplicate_dates'] == True

    def test_validate_invalid_target_classes(self, config):
        """Test validation detects invalid target classes."""
        config_path, data_path = config
        loader = DataLoader(config_path)
        df = loader.load(data_path)

        # Add invalid class
        df.loc[0, 'Target_Class'] = 'INVALID'
        checks = loader.validate(df)

        assert checks['target_classes_valid'] == False
        assert 'INVALID' in checks['invalid_target_classes']

    def test_validate_or_raise(self, config):
        """Test validate_or_raise raises on bad data."""
        config_path, data_path = config
        loader = DataLoader(config_path)
        df = loader.load(data_path)

        # Add null - should raise
        df.loc[0, 'RSI'] = np.nan

        with pytest.raises(ValueError, match="Data validation failed"):
            loader.validate_or_raise(df)

    def test_load_and_validate_convenience(self, config):
        """Test convenience function."""
        config_path, data_path = config
        df, checks = load_and_validate(config_path, data_path)

        assert len(df) == 100
        assert checks['has_nulls'] == False


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
