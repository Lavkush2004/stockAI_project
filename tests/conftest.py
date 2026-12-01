"""
Pytest Configuration
Shared fixtures and configuration for all tests.
"""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import tempfile
import yaml


@pytest.fixture(scope="session")
def project_root():
    """Return project root directory."""
    return Path(__file__).parent.parent


@pytest.fixture(scope="session")
def sample_dataframe():
    """Create a sample DataFrame matching the stock data schema."""
    n = 1000
    dates = pd.date_range('2018-01-01', periods=n, freq='B')

    # All features from the dataset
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
def temp_config(sample_dataframe):
    """Create temporary config files for testing."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)

        # Data file
        data_path = tmpdir / "test_data.csv"
        sample_dataframe.to_csv(data_path, index=False)

        # Config
        config = {
            'data': {
                'path': str(data_path),
                'date_column': 'Date',
                'target_class_column': 'Target_Class',
                'target_price_column': 'Target_Price',
                'target_return_column': 'Target_Return',
                'encoding': 'utf-8',
                'parse_dates': True
            },
            'split': {
                'train_ratio': 0.7,
                'val_ratio': 0.15,
                'test_ratio': 0.15,
                'chronological': True,
                'gap_days': 0
            },
            'classification': {
                'models': [
                    {'name': 'xgboost', 'enabled': True},
                    {'name': 'knn', 'enabled': True},
                    {'name': 'catboost', 'enabled': True}
                ],
                'imbalance': {
                    'method': 'smote',
                    'sampling_strategy': 'auto',
                    'k_neighbors': 5,
                    'random_state': 42
                },
                'cv': {
                    'n_splits': 3,
                    'type': 'TimeSeriesSplit',
                    'gap': 0
                },
                'tuning': {
                    'method': 'RandomizedSearchCV',
                    'n_iter': 5,  # Small for testing
                    'random_state': 42,
                    'n_jobs': 1,
                    'verbose': 0
                },
                'metrics': {
                    'primary': 'f1_macro',
                    'secondary': ['recall_buy', 'recall_sell', 'precision_buy', 'precision_sell']
                },
                'calibration': {
                    'method': 'isotonic',
                    'cv': 2,
                    'ensemble': True
                },
                'shap': {
                    'sample_size': 100,
                    'max_display': 10,
                    'plot_types': ['bar']
                }
            },
            'regression': {
                'models': [
                    {'name': 'xgboost', 'enabled': True},
                    {'name': 'linear', 'enabled': True}
                ],
                'cv': {
                    'n_splits': 3,
                    'type': 'TimeSeriesSplit',
                    'gap': 0
                },
                'tuning': {
                    'method': 'RandomizedSearchCV',
                    'n_iter': 5,
                    'random_state': 42,
                    'n_jobs': 1,
                    'verbose': 0
                },
                'metrics': {
                    'primary': 'mae',
                    'secondary': ['rmse', 'mape', 'directional_accuracy']
                },
                'prediction_intervals': {
                    'method': 'conformal',
                    'confidence_level': 0.95
                }
            },
            'features': {
                'classification': [
                    'RSI', 'MACD', 'MACD_Signal', 'BB_Upper', 'BB_Middle', 'BB_Lower',
                    'Daily_Return', 'Open_Close_Diff', 'High_Low_Diff',
                    'MA_10', 'MA_20', 'MA_50',
                    'Close_Lag_1', 'Close_Lag_5', 'Close_Lag_10', 'Close_Lag_20',
                    'Volume_Change', 'Volume_MA',
                    'NIFTY_Return', 'NIFTY_Volatility', 'SP500', 'NASDAQ', 'VIX', 'CRUDE_OIL', 'GOLD'
                ],
                'regression': [
                    'RSI', 'MACD', 'MACD_Signal', 'BB_Upper', 'BB_Middle', 'BB_Lower',
                    'Daily_Return', 'Open_Close_Diff', 'High_Low_Diff',
                    'MA_10', 'MA_20', 'MA_50',
                    'Close_Lag_1', 'Close_Lag_5', 'Close_Lag_10', 'Close_Lag_20',
                    'Volume_Change', 'Volume_MA',
                    'NIFTY_Return', 'NIFTY_Volatility', 'SP500', 'NASDAQ', 'VIX', 'CRUDE_OIL', 'GOLD',
                    'Open_df', 'High_df', 'Low_df', 'Close_df', 'Adj Close',
                    'NIFTY_Close', 'SENSEX'
                ]
            },
            'api': {
                'host': '0.0.0.0',
                'port': 8000,
                'timeout': 30,
                'max_batch_size': 10,
                'workers': 1,
                'enable_drift_detection': False,
                'psi_threshold': 0.2
            }
        }

        config_path = tmpdir / "config.yaml"
        with open(config_path, 'w') as f:
            yaml.dump(config, f)

        # Feature config
        feature_config = {
            'classification_features': config['features']['classification'],
            'regression_features': config['features']['regression'],
            'features': {}
        }
        for feat in config['features']['classification']:
            feature_config['features'][feat] = {'classification': True, 'regression': True}
        for feat in config['features']['regression']:
            if feat not in feature_config['features']:
                feature_config['features'][feat] = {'classification': False, 'regression': True}

        feature_config_path = tmpdir / "feature_config.yaml"
        with open(feature_config_path, 'w') as f:
            yaml.dump(feature_config, f)

        yield {
            'config_path': str(config_path),
            'feature_config_path': str(feature_config_path),
            'data_path': str(data_path),
            'tmpdir': tmpdir
        }


@pytest.fixture
def classification_data(temp_config):
    """Create prepared classification data."""
    from features.classification import ClassificationFeatureEngineer

    config_path = temp_config['config_path']
    feature_config_path = temp_config['feature_config_path']

    import yaml
    with open(config_path) as f:
        config = yaml.safe_load(f)

    df = pd.read_csv(config['data']['path'], parse_dates=['Date'])

    engineer = ClassificationFeatureEngineer(config_path, feature_config_path)
    X, y = engineer.prepare(df)

    return X, y


@pytest.fixture
def regression_data(temp_config):
    """Create prepared regression data."""
    from features.classification import RegressionFeatureEngineer

    config_path = temp_config['config_path']
    feature_config_path = temp_config['feature_config_path']

    import yaml
    with open(config_path) as f:
        config = yaml.safe_load(f)

    df = pd.read_csv(config['data']['path'], parse_dates=['Date'])

    engineer = RegressionFeatureEngineer(config_path, feature_config_path)
    X, y = engineer.prepare(df)

    return X, y


# Pytest configuration
def pytest_configure(config):
    """Configure pytest."""
    config.addinivalue_line(
        "markers", "slow: marks tests as slow (deselect with '-m \"not slow\"')"
    )
    config.addinivalue_line(
        "markers", "integration: marks tests as integration tests"
    )
    config.addinivalue_line(
        "markers", "gpu: marks tests as requiring GPU"
    )