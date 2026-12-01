"""Pydantic schemas for stockAI API."""

from typing import Optional, Dict, Any, List
from pydantic import BaseModel, Field, ConfigDict
from enum import Enum


class TargetClass(str, Enum):
    """Target class enumeration."""
    HOLD = "HOLD"
    BUY = "BUY"
    SELL = "SELL"


class ClassificationRequest(BaseModel):
    """Request for classification prediction."""
    model_config = ConfigDict(extra="forbid")

    features: Dict[str, float] = Field(..., description="Feature dictionary")
    return_probabilities: bool = Field(True, description="Return class probabilities")
    confidence_threshold: Optional[float] = Field(None, ge=0, le=1, description="Confidence threshold for prediction")


class ClassificationResponse(BaseModel):
    """Response for classification prediction."""
    model_config = ConfigDict(extra="forbid")

    predicted_class: TargetClass
    probabilities: Optional[Dict[TargetClass, float]] = None
    confidence: float = Field(..., ge=0, le=1, description="Model confidence")
    confidence_flag: bool = Field(..., description="Whether confidence exceeds threshold")
    model_version: str
    probabilities_calibrated: bool = False
    drift_detected: bool = False
    drift_score: Optional[float] = None


class RegressionRequest(BaseModel):
    """Request for regression prediction."""
    model_config = ConfigDict(extra="forbid")

    features: Dict[str, float] = Field(..., description="Feature dictionary")
    return_interval: bool = Field(True, description="Return prediction interval")
    confidence_level: float = Field(0.95, ge=0.5, le=0.99, description="Confidence level for interval")


class RegressionResponse(BaseModel):
    """Response for regression prediction."""
    model_config = ConfigDict(extra="forbid")

    predicted_price: float
    prediction_interval: Optional[Dict[str, float]] = Field(None, description="Lower and upper bounds")
    confidence_level: Optional[float] = None
    confidence_flag: bool = Field(..., description="Whether prediction is reliable")
    model_version: str
    drift_detected: bool = False
    drift_score: Optional[float] = None


class HealthResponse(BaseModel):
    """Health check response."""
    model_config = ConfigDict(extra="forbid")

    status: str = Field(..., description="Service status: healthy, degraded, unhealthy")
    version: str
    models_loaded: Dict[str, bool] = Field(..., description="Model loading status")
    drift_status: Dict[str, Any] = Field(default_factory=dict, description="Drift detection status")
    uptime_seconds: float
