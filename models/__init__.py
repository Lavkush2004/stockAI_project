"""
Models Module
All model implementations for classification and regression.
"""

from models.base import (
    BaseModel,
    BaseClassifier,
    BaseRegressor,
    ModelMetadata,
    save_model_with_metadata,
    load_model_with_metadata,
)

__all__ = [
    "BaseModel",
    "BaseClassifier",
    "BaseRegressor",
    "ModelMetadata",
    "save_model_with_metadata",
    "load_model_with_metadata",
]

__version__ = "1.0.0"