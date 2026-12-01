"""
API Schemas
Pydantic models for request/response validation.
"""

from typing import Dict, List, Optional, Any
from pydantic import BaseModel, Field, field_validator
from enum import Enum


class SignalClass(str, Enum):
    HOLD = "HOLD"
    BUY = "BUY"
    SELL = "SELL"


class ClassificationFeatures(BaseModel):
    """Features for classification prediction (REDUCED: 8 features)."""
    # Technical indicators (non-redundant)
    RSI: float = Field(..., ge=0, le=100, description="Relative Strength Index - Momentum oscillator")
    MACD: float = Field(..., description="MACD line - Trend + momentum")

    # Price action
    Daily_Return: float = Field(..., description="Daily return percentage - Price momentum")
    High_Low_Diff: float = Field(..., description="High - Low price range - Volatility proxy")

    # Volume
    Volume_MA: float = Field(..., description="Volume Moving Average - Volume trend")

    # Market context
    NIFTY_Return: float = Field(..., description="NIFTY50 daily return - Market direction")
    NIFTY_Volatility: float = Field(..., description="NIFTY50 rolling volatility - Market regime")
    VIX: float = Field(..., description="VIX index - Fear gauge / Volatility regime")

    class Config:
        # Clients may send the older full feature set; unused fields are
        # ignored while the required reduced feature set remains validated.
        extra = "ignore"


class RegressionFeatures(BaseModel):
    """Features for regression prediction (REDUCED: 13 features)."""
    # Price level (single representative)
    Close_df: float = Field(..., description="Closing price - Primary price level")

    # Technical indicators
    RSI: float = Field(..., ge=0, le=100, description="Relative Strength Index - Momentum oscillator")
    MACD: float = Field(..., description="MACD line - Trend + momentum")

    # Trend
    MA_20: float = Field(..., description="20-period Moving Average - Primary trend")

    # Price action
    Daily_Return: float = Field(..., description="Daily return percentage - Price momentum")
    High_Low_Diff: float = Field(..., description="High - Low price range - Volatility proxy")

    # Volume
    Volume_MA: float = Field(..., description="Volume Moving Average - Volume trend")

    # Lags (most important)
    Close_Lag_1: float = Field(..., description="Previous day close - Strongest predictor")
    Close_Lag_5: float = Field(..., description="5-day lag close - Weekly pattern")

    # Market context
    NIFTY_Return: float = Field(..., description="NIFTY50 daily return - Market direction")
    NIFTY_Close: float = Field(..., description="NIFTY50 close level - Market level")
    SP500: float = Field(..., description="S&P 500 level - Global market proxy")
    VIX: float = Field(..., description="VIX index - Volatility regime")

    class Config:
        extra = "ignore"
        populate_by_name = True


class ClassificationResponse(BaseModel):
    """Classification prediction response."""
    prediction: SignalClass
    prediction_class: int = Field(..., ge=0, le=2)
    probabilities: Dict[str, float] = Field(..., description="Class probabilities")
    confidence: float = Field(..., ge=0, le=1)
    is_confident: bool
    confidence_threshold: float = Field(default=0.6)


class RegressionResponse(BaseModel):
    """Regression prediction response."""
    predicted_price: float = Field(..., description="Predicted target price")
    prediction_interval: Dict[str, float] = Field(..., description="Interval bounds")
    interval_width: float
    relative_width: float


class BatchClassificationRequest(BaseModel):
    """Batch classification request."""
    samples: List[ClassificationFeatures] = Field(..., min_length=1, max_length=100)


class BatchClassificationResponse(BaseModel):
    """Batch classification response."""
    predictions: List[ClassificationResponse]


class BatchRegressionRequest(BaseModel):
    """Batch regression request."""
    samples: List[RegressionFeatures] = Field(..., min_length=1, max_length=100)


class BatchRegressionResponse(BaseModel):
    """Batch regression response."""
    predictions: List[RegressionResponse]


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    version: str
    models_loaded: Dict[str, bool]
    drift_detected: Optional[bool] = None


class ErrorResponse(BaseModel):
    """Error response."""
    error: str
    detail: Optional[str] = None
    code: str = "PREDICTION_ERROR"


class DriftResponse(BaseModel):
    """Drift detection response."""
    drift_detected: bool
    psi_values: Dict[str, float]
    threshold: float
    features_above_threshold: List[str]
