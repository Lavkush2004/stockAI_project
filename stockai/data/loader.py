"""Data loading module for stockAI."""

import logging
from pathlib import Path
from typing import Optional

import pandas as pd

from stockai.config import get_settings

logger = logging.getLogger(__name__)


class DataLoader:
    """Load and preprocess stock data from CSV."""

    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize DataLoader.

        Args:
            config_path: Optional path to config file.
        """
        self.settings = get_settings() if config_path is None else None
        self._data: Optional[pd.DataFrame] = None

    def load(self, file_path: Optional[str] = None) -> pd.DataFrame:
        """
        Load data from CSV file.

        Args:
            file_path: Path to CSV file. If None, uses path from settings.

        Returns:
            Loaded DataFrame with parsed dates.
        """
        if file_path is None:
            file_path = self.settings.data.path

        path = Path(file_path)
        if not path.exists():
            # Try relative to project root
            project_root = Path(__file__).parent.parent.parent
            path = project_root / file_path

        if not path.exists():
            raise FileNotFoundError(f"Data file not found: {file_path}")

        logger.info(f"Loading data from {path}")

        # Load CSV
        df = pd.read_csv(path)

        # Parse date column
        date_col = self.settings.data.date_column
        if date_col in df.columns:
            df[date_col] = pd.to_datetime(df[date_col])
            df = df.sort_values(date_col).reset_index(drop=True)
            logger.info(f"Data loaded: {len(df)} rows, date range: {df[date_col].min()} to {df[date_col].max()}")
        else:
            logger.warning(f"Date column '{date_col}' not found in data")

        self._data = df
        return df

    def get_data(self) -> pd.DataFrame:
        """
        Get loaded data (loads if not already loaded).

        Returns:
            DataFrame with stock data.
        """
        if self._data is None:
            return self.load()
        return self._data


def load_data(file_path: Optional[str] = None) -> pd.DataFrame:
    """
    Convenience function to load data.

    Args:
        file_path: Optional path to CSV file.

    Returns:
        Loaded DataFrame.
    """
    loader = DataLoader()
    return loader.load(file_path)