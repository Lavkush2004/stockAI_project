"""
Pipeline Module
Training and prediction pipelines.
"""

from pipeline.train_classification import main as train_classification
from pipeline.train_regression import main as train_regression
from pipeline.predict import StockPredictor

__all__ = [
    "train_classification",
    "train_regression",
    "StockPredictor",
]

__version__ = "1.0.0"