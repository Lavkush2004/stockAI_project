"""
Tests for Feature Engineering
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

from features.classification import ClassificationFeatureEngineer, RegressionFeatureEngineer


class TestFeatureEngineering:
    """Test feature preparation for classification and regression."""

    @pytest.fixture
    def sample_data(self):
        """Create sample data with all required features."""
        n = 200
        dates = pd.date_range('2018-01-01', periods=n, freq='B')

        cls_features = [
            'RSI', 'MACD', 'MACD_Signal', 'BB_Upper', 'BB_Middle', 'BB_Lower',
            'Daily_Return', 'Open_Close_Diff', 'High_Low_Diff',
            'MA_10', 'MA_20', 'MA_50',
            'Close_Lag_1', 'Close_Lag_5', 'Close_Lag_10', 'Close_Lag_20',
            'Volume_Change', 'Volume_MA',
            'NIFTY_Return', 'NIFTY_Volatility', 'SP500', 'NASDAQ', 'VIX', 'CRUDE_OIL', 'GOLD'
        ]

        reg_features = cls_features + [
            'Open_df', 'High_df', 'Low_df', 'Close_df', 'Adj Close',
            'NIFTY_Close', 'SENSEX'
        ]

        all_features = list(set(cls_features + reg_features))

        data = {'Date': dates}
        for feat in all_features:
            if 'Return' in feat or 'Diff' in feat or 'Change' in feat:
                data[feat] = np.random.randn(n) * 0.02
            elif 'RSI' in feat:
                data[feat] = np.random.uniform(0, 100, n)
            elif 'MACD' in feat:
                data[feat] = np.random.randn(n)
            elif 'BB_' in feat or 'MA_' in feat or 'Close_Lag' in feat or 'Close' in feat or 'NIFTY' in feat or 'SENSEX' in feat:
                data[feat] = np.random.uniform(100, 20000, n)
            elif 'Volume' in feat:
                data[feat] = np.random.randn(n) * 0.5
            elif feat in ['VIX', 'CRUDE_OIL', 'GOLD']:
                data[feat] = np.random.uniform(10, 100, n)
            elif feat in ['SP500', 'NASDAQ']:
                data[feat] = np.random.uniform(2000, 10000, n)
            else:
                data[feat] = np.random.randn(n)

        data['Target_Class'] = np.random.choice(['HOLD', 'BUY', 'SELL'], n, p=[0.6, 0.2, 0.2])
        data['Target_Price'] = np.random.uniform(100, 2000, n)
        data['Target_Return'] = np.random.randn(n) * 0.02

        return pd.DataFrame(data)

    @pytest.fixture
    def config_files(self, sample_data):
        """Create temporary config files."""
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
                }
            }
            config_path = tmpdir / "config.yaml"
            with open(config_path, 'w') as f:
                yaml.dump(config, f)

            feature_config = {
                'classification_features': [
                    'RSI', 'MACD', 'MACD_Signal', 'BB_Upper', 'BB_Middle', 'BB_Lower',
                    'Daily_Return', 'Open_Close_Diff', 'High_Low_Diff',
                    'MA_10', 'MA_20', 'MA_50',
                    'Close_Lag_1', 'Close_Lag_5', 'Close_Lag_10', 'Close_Lag_20',
                    'Volume_Change', 'Volume_MA',
                    'NIFTY_Return', 'NIFTY_Volatility', 'SP500', 'NASDAQ', 'VIX', 'CRUDE_OIL', 'GOLD'
                ],
                'regression_features': [
                    'RSI', 'MACD', 'MACD_Signal', 'BB_Upper', 'BB_Middle', 'BB_Lower',
                    'Daily_Return', 'Open_Close_Diff', 'High_Low_Diff',
                    'MA_10', 'MA_20', 'MA_50',
                    'Close_Lag_1', 'Close_Lag_5', 'Close_Lag_10', 'Close_Lag_20',
                    'Volume_Change', 'Volume_MA',
                    'NIFTY_Return', 'NIFTY_Volatility', 'SP500', 'NASDAQ', 'VIX', 'CRUDE_OIL', 'GOLD',
                    'Open_df', 'High_df', 'Low_df', 'Close_df', 'Adj Close',
                    'NIFTY_Close', 'SENSEX'
                ],
                'features': {}
            }
            for feat in feature_config['classification_features']:
                feature_config['features'][feat] = {'classification': True, 'regression': True}
            for feat in feature_config['regression_features']:
                if feat not in feature_config['features']:
                    feature_config['features'][feat] = {'classification': False, 'regression': True}

            feature_config_path = tmpdir / "feature_config.yaml"
            with open(feature_config_path, 'w') as f:
                yaml.dump(feature_config, f)

            yield str(config_path), str(feature_config_path)

    def test_classification_feature_engineer(self, config_files):
        """Test classification feature preparation."""
        config_path, feature_config_path = config_files

        engineer = ClassificationFeatureEngineer(config_path, feature_config_path)

        # Load data
        import yaml
        with open(config_path) as f:
            config = yaml.safe_load(f)
        df = pd.read_csv(config['data']['path'], parse_dates=['Date'])

        X, y = engineer.prepare(df)

        # Check shapes
        assert X.shape[0] == len(df)
        assert X.shape[1] == len(engineer.get_feature_names())
        assert y.shape[0] == len(df)

        # Check target encoding
        assert set(y.unique()) <= {0, 1, 2}
        assert y.notna().all()

        # Check features have no NaN
        assert X.notna().all().all()

        # Check features have no infinite
        assert np.isfinite(X.select_dtypes(include=[np.number])).all().all()

    def test_regression_feature_engineer(self, config_files):
        """Test regression feature preparation."""
        config_path, feature_config_path = config_files

        engineer = RegressionFeatureEngineer(config_path, feature_config_path)

        import yaml
        with open(config_path) as f:
            config = yaml.safe_load(f)
        df = pd.read_csv(config['data']['path'], parse_dates=['Date'])

        X, y = engineer.prepare(df)

        # Check shapes
        assert X.shape[0] == len(df)
        assert X.shape[1] == len(engineer.get_feature_names())
        assert y.shape[0] == len(df)

        # Check target is continuous
        assert y.dtype in [np.float64, np.float32]
        assert y.notna().all()

        # Check features
        assert X.notna().all().all()
        assert np.isfinite(X.select_dtypes(include=[np.number])).all().all()

    def test_classification_vs_regression_features(self, config_files):
        """Test that regression has more features than classification."""
        config_path, feature_config_path = config_files

        cls_engineer = ClassificationFeatureEngineer(config_path, feature_config_path)
        reg_engineer = RegressionFeatureEngineer(config_path, feature_config_path)

        cls_features = set(cls_engineer.get_feature_names())
        reg_features = set(reg_engineer.get_feature_names())

        # Regression should have all classification features plus more
        assert cls_features.issubset(reg_features)
        assert len(reg_features) > len(cls_features)

        # Price level features should only be in regression
        price_features = {'Open_df', 'High_df', 'Low_df', 'Close_df', 'Adj Close', 'NIFTY_Close', 'SENSEX'}
        assert price_features.issubset(reg_features)
        assert price_features.isdisjoint(cls_features)

    def test_missing_features_raises(self, config_files):
        """Test that missing features raise error."""
        config_path, feature_config_path = config_files

        engineer = ClassificationFeatureEngineer(config_path, feature_config_path)

        import yaml
        with open(config_path) as f:
            config = yaml.safe_load(f)
        df = pd.read_csv(config['data']['path'], parse_dates=['Date'])

        # Drop a required feature
        df = df.drop(columns=['RSI'])

        with pytest.raises(ValueError, match="Missing features"):
            engineer.prepare(df)

    def test_feature_metadata(self, config_files):
        """Test feature metadata retrieval."""
        config_path, feature_config_path = config_files

        engineer = ClassificationFeatureEngineer(config_path, feature_config_path)
        metadata = engineer.get_feature_metadata()

        assert len(metadata) == len(engineer.get_feature_names())
        for feat in engineer.get_feature_names():
            assert feat in metadata
            assert 'type' in metadata[feat]
            assert 'description' in metadata[feat]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
