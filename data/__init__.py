"""
Data Module
Data loading, validation, and splitting utilities.
"""

from data.loader import DataLoader, load_and_validate
from data.splitter import ChronologicalSplitter, TimeSeriesSplitter, create_cv_splitter

__all__ = [
    "DataLoader",
    "load_and_validate",
    "ChronologicalSplitter",
    "TimeSeriesSplitter",
    "create_cv_splitter",
]

__version__ = "1.0.0"