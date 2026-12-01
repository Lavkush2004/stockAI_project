"""Pytest configuration and fixtures for stockAI."""

import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta


@pytest.fixture
def sample_data() -> pd.DataFrame:
    """Create sample stock data for testing."""
    np.random.seed(42)
    n = 200
    dates = [datetime(2018, 4, 2) + timedelta(days=i) for i in range(n)]

    # Generate realistic stock data
    base_price = 3000
    returns = np.random.normal(0.0005, 0.015, n)
    prices = base_price * np.exp(np.cumsum(returns))

    data = {
        "Date": dates,
        "Open_df": prices * (1 + np.random.normal(0, 0.002, n)),
        "High_df": prices * (1 + np.abs(np.random.normal(0.005, 0.003, n))),
        "Low_df": prices * (1 - np.abs(np.random.normal(0.005, 0.003, n))),
        "Close_df": prices,
        "Volume_df": np.random.randint(100000, 5000000, n),
        "Daily_Return": returns,
        "Open_Close_Diff": np.random.normal(0, 10, n),
        "High_Low_Diff": np.random.uniform(20, 100, n),
        "MA_10": pd.Series(prices).rolling(10).mean().bfill().values,
        "MA_20": pd.Series(prices).rolling(20).mean().bfill().values,
        "MA_50": pd.Series(prices).rolling(50).mean().bfill().values,
        "RSI": np.random.uniform(20, 80, n),
        "MACD": np.random.normal(0, 20, n),
        "MACD_Signal": np.random.normal(0, 15, n),
        "BB_Upper": prices * 1.02,
        "BB_Middle": prices,
        "BB_Lower": prices * 0.98,
        "Volume_Change": np.random.normal(0, 0.1, n),
        "Volume_MA": np.random.randint(500000, 2000000, n),
        "Close_Lag_1": np.roll(prices, 1),
        "Close_Lag_5": np.roll(prices, 5),
        "Close_Lag_10": np.roll(prices, 10),
        "Close_Lag_20": np.roll(prices, 20),
        "NIFTY_Close": 18000 + np.cumsum(np.random.normal(0, 50, n)),
        "NIFTY_Return": np.random.normal(0.0003, 0.01, n),
        "NIFTY_Volatility": np.random.uniform(0.1, 0.3, n),
        "SP500": 4000 + np.cumsum(np.random.normal(0, 10, n)),
        "NASDAQ": 13000 + np.cumsum(np.random.normal(0, 30, n)),
        "NIFTY50": 18000 + np.cumsum(np.random.normal(0, 50, n)),
        "SENSEX": 60000 + np.cumsum(np.random.normal(0, 100, n)),
        "VIX": np.random.uniform(10, 30, n),
        "CRUDE_OIL": np.random.uniform(60, 90, n),
        "GOLD": np.random.uniform(1800, 2000, n),
        "Target_Price": np.roll(prices, -1),
        "Target_Return": np.roll(returns, -1),
        "Target_Class": np.random.choice(["HOLD", "BUY", "SELL"], n, p=[0.6, 0.2, 0.2]),
        "Adj Close": prices,
    }

    df = pd.DataFrame(data)
    # Fix last row targets (no future data)
    df.loc[df.index[-1], "Target_Price"] = df.loc[df.index[-1], "Close_df"]
    df.loc[df.index[-1], "Target_Return"] = 0
    df.loc[df.index[-1], "Target_Class"] = "HOLD"

    return df


@pytest.fixture
def sample_data_small() -> pd.DataFrame:
    """Create small sample data for quick tests."""
    np.random.seed(42)
    n = 50
    dates = [datetime(2018, 4, 2) + timedelta(days=i) for i in range(n)]
    base_price = 3000
    returns = np.random.normal(0.0005, 0.015, n)
    prices = base_price * np.exp(np.cumsum(returns))

    data = {
        "Date": dates,
        "Open_df": prices,
        "High_df": prices * 1.01,
        "Low_df": prices * 0.99,
        "Close_df": prices,
        "Volume_df": np.random.randint(100000, 5000000, n),
        "Daily_Return": returns,
        "RSI": np.random.uniform(20, 80, n),
        "MACD": np.random.normal(0, 20, n),
        "MA_20": pd.Series(prices).rolling(20).mean().fillna(method='bfill').values,
        "Volume_MA": np.random.randint(500000, 2000000, n),
        "Close_Lag_1": np.roll(prices, 1),
        "Close_Lag_5": np.roll(prices, 5),
        "NIFTY_Return": np.random.normal(0.0003, 0.01, n),
        "NIFTY_Volatility": np.random.uniform(0.1, 0.3, n),
        "NIFTY_Close": 18000 + np.cumsum(np.random.normal(0, 50, n)),
        "SP500": 4000 + np.cumsum(np.random.normal(0, 10, n)),
        "VIX": np.random.uniform(10, 30, n),
        "Target_Price": np.roll(prices, -1),
        "Target_Class": np.random.choice(["HOLD", "BUY", "SELL"], n, p=[0.6, 0.2, 0.2]),
    }
    df = pd.DataFrame(data)
    df.loc[df.index[-1], "Target_Price"] = df.loc[df.index[-1], "Close_df"]
    df.loc[df.index[-1], "Target_Class"] = "HOLD"
    return df
