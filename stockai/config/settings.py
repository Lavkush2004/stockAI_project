"""Configuration settings loader for stockAI."""

from pathlib import Path
from typing import Any
import yaml
from pydantic import BaseModel, Field


class DataConfig(BaseModel):
    """Data configuration."""
    path: str
    date_column: str
    target_class_column: str
    target_price_column: str
    target_return_column: str


class SplitConfig(BaseModel):
    """Train/test split configuration."""
    train_ratio: float
    val_ratio: float
    test_ratio: float
    chronological: bool
    gap_days: int


class ClassificationConfig(BaseModel):
    """Classification model configuration."""
    models: list[str]
    imbalance_method: str
    cv_folds: int
    cv_type: str
    random_search_iter: int
    primary_metric: str
    secondary_metrics: list[str]
    calibration_method: str
    shap_sample_size: int


class RegressionConfig(BaseModel):
    """Regression model configuration."""
    models: list[str]
    cv_folds: int
    cv_type: str
    random_search_iter: int
    primary_metric: str
    secondary_metrics: list[str]
    prediction_interval_method: str
    confidence_level: float


class FeatureConfig(BaseModel):
    """Feature configuration."""
    classification: list[str]
    regression: list[str]


class APIConfig(BaseModel):
    """API configuration."""
    host: str
    port: int
    timeout: int
    max_batch_size: int
    enable_drift_detection: bool
    psi_threshold: float
    classification_model_path: str = "models/classification/catboost/catboost_model.joblib"
    classification_calibrator_path: str = "models/classification/catboost_calibrator.joblib"
    classification_metadata_path: str = "models/classification/catboost_calibrated/catboost_calibrated_metadata.json"
    regression_model_path: str = "models/regression/xgboost/xgboost_reg_model.joblib"
    regression_metadata_path: str = "models/regression/xgboost/xgboost_reg_metadata.json"
    regression_training_summary_path: str = "models/regression/training_summary.json"
    classification_confidence_threshold: float = Field(default=0.6, ge=0, le=1)
    drift_zscore_threshold: float = Field(default=3.0, gt=0)
    max_relative_interval_width: float = Field(default=0.25, gt=0)
    cors_origins: list[str] = Field(default_factory=lambda: [
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ])


class Settings(BaseModel):
    """Main settings container."""
    data: DataConfig
    split: SplitConfig
    classification: ClassificationConfig
    regression: RegressionConfig
    features: FeatureConfig
    api: APIConfig


def load_settings(config_path: str | Path | None = None) -> Settings:
    """
    Load settings from YAML file.

    Args:
        config_path: Path to settings.yaml. If None, uses default location.

    Returns:
        Settings object with all configuration.
    """
    if config_path is None:
        config_path = Path(__file__).parent / "settings.yaml"

    with open(config_path, "r") as f:
        config_dict = yaml.safe_load(f)

    return Settings(**config_dict)


# Global settings instance
_settings: Settings | None = None


def get_settings() -> Settings:
    """Get global settings instance (singleton)."""
    global _settings
    if _settings is None:
        _settings = load_settings()
    return _settings
