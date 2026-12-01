"""
Base Model Interface
Defines the common interface for all models.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
import joblib
from pathlib import Path
import logging

from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin

logger = logging.getLogger(__name__)


class BaseModel(BaseEstimator, ABC):
    """Abstract base class for all models."""

    def __init__(self, name: str, config: Optional[Dict] = None):
        self.name = name
        self.config = config or {}
        self.model = None
        self.is_fitted = False
        self.feature_names: List[str] = []
        self.metadata: Dict = {}

    @abstractmethod
    def fit(self, X: pd.DataFrame, y: pd.Series, **kwargs) -> 'BaseModel':
        """Train the model."""
        pass

    @abstractmethod
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Make predictions."""
        pass

    @abstractmethod
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Predict class probabilities (classification) or prediction intervals (regression)."""
        pass

    def save(self, path: Union[str, Path]) -> None:
        """Save model to disk."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        save_dict = {
            'model': self.model,
            'name': self.name,
            'config': self.config,
            'feature_names': self.feature_names,
            'metadata': self.metadata,
            'is_fitted': self.is_fitted,
            'extra_state': {
                key: value for key, value in self.__dict__.items()
                if key not in {'model', 'name', 'config', 'feature_names', 'metadata', 'is_fitted'}
            },
        }
        joblib.dump(save_dict, path)
        logger.info(f"Model saved to {path}")

    @classmethod
    def load(cls, path: Union[str, Path]) -> 'BaseModel':
        """Load model from disk."""
        path = Path(path)
        save_dict = joblib.load(path)

        # Concrete models accept configuration as their first argument; the
        # persisted model name is restored separately for legacy artifacts.
        instance = cls(save_dict['config'])
        instance.name = save_dict['name']
        instance.model = save_dict['model']
        instance.feature_names = save_dict['feature_names']
        instance.metadata = save_dict['metadata']
        instance.is_fitted = save_dict['is_fitted']
        instance.__dict__.update(save_dict.get('extra_state', {}))

        logger.info(f"Model loaded from {path}")
        return instance

    def get_params(self, deep: bool = True) -> Dict:
        """Get model parameters."""
        if self.model and hasattr(self.model, 'get_params'):
            return self.model.get_params(deep=deep)
        return self.config.copy()

    def set_params(self, **params) -> 'BaseModel':
        """Set model parameters."""
        if self.model and hasattr(self.model, 'set_params'):
            self.model.set_params(**params)
        self.config.update(params)
        return self


class BaseClassifier(BaseModel, ClassifierMixin):
    """Base class for classification models."""

    def __init__(self, name: str, config: Optional[Dict] = None):
        super().__init__(name, config)
        self.classes_: List[str] = []

    @abstractmethod
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Predict class probabilities. Returns shape (n_samples, n_classes)."""
        pass

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict class labels."""
        proba = self.predict_proba(X)
        return np.argmax(proba, axis=1)

    def get_class_names(self) -> List[str]:
        """Get class names in order of probability columns."""
        return self.classes_


class BaseRegressor(BaseModel, RegressorMixin):
    """Base class for regression models."""

    def __init__(self, name: str, config: Optional[Dict] = None):
        super().__init__(name, config)

    @abstractmethod
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict continuous values."""
        pass

    @abstractmethod
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """
        Predict prediction intervals.
        Returns shape (n_samples, 2) for [lower, upper] bounds.
        """
        pass

    def predict_interval(self, X: pd.DataFrame, alpha: float = 0.05) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Predict with confidence interval.

        Returns:
            (predictions, lower_bounds, upper_bounds)
        """
        preds = self.predict(X)
        intervals = self.predict_proba(X)
        return preds, intervals[:, 0], intervals[:, 1]


class ModelMetadata:
    """Standardized metadata for model artifacts."""

    def __init__(self, model_name: str, task_type: str):
        self.model_name = model_name
        self.task_type = task_type  # 'classification' or 'regression'
        self.training_date = None
        self.training_duration_seconds = None
        self.data_shape = None
        self.feature_names = []
        self.hyperparameters = {}
        self.cv_scores = {}
        self.best_params = {}
        self.metrics = {}
        self.feature_importance = None
        self.shap_values = None
        self.calibration_info = {}
        self.version = "1.0"

    def to_dict(self) -> Dict:
        return {
            'model_name': self.model_name,
            'task_type': self.task_type,
            'training_date': self.training_date.isoformat() if self.training_date else None,
            'training_duration_seconds': self.training_duration_seconds,
            'data_shape': self.data_shape,
            'feature_names': self.feature_names,
            'hyperparameters': self.hyperparameters,
            'cv_scores': self.cv_scores,
            'best_params': self.best_params,
            'metrics': self.metrics,
            'feature_importance': self.feature_importance.tolist() if self.feature_importance is not None else None,
            'calibration_info': self.calibration_info,
            'version': self.version
        }

    @classmethod
    def from_dict(cls, data: Dict) -> 'ModelMetadata':
        meta = cls(data['model_name'], data['task_type'])
        meta.training_date = pd.Timestamp(data['training_date']) if data['training_date'] else None
        meta.training_duration_seconds = data['training_duration_seconds']
        meta.data_shape = data['data_shape']
        meta.feature_names = data['feature_names']
        meta.hyperparameters = data['hyperparameters']
        meta.cv_scores = data['cv_scores']
        meta.best_params = data['best_params']
        meta.metrics = data['metrics']
        meta.feature_importance = np.array(data['feature_importance']) if data['feature_importance'] else None
        meta.calibration_info = data['calibration_info']
        meta.version = data['version']
        return meta


def save_model_with_metadata(model: BaseModel, metadata: ModelMetadata,
                              model_dir: Union[str, Path]) -> None:
    """Save model and metadata together."""
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)

    model_path = model_dir / f"{model.name}_model.joblib"
    meta_path = model_dir / f"{model.name}_metadata.json"

    model.save(model_path)

    import json
    with open(meta_path, 'w') as f:
        json.dump(metadata.to_dict(), f, indent=2, default=str)

    logger.info(f"Model and metadata saved to {model_dir}")


def load_model_with_metadata(model_class, model_dir: Union[str, Path],
                              model_name: str) -> Tuple[BaseModel, ModelMetadata]:
    """Load model and metadata together."""
    model_dir = Path(model_dir)
    model_path = model_dir / f"{model_name}_model.joblib"
    meta_path = model_dir / f"{model_name}_metadata.json"

    model = model_class.load(model_path)

    import json
    with open(meta_path) as f:
        metadata = ModelMetadata.from_dict(json.load(f))

    return model, metadata
