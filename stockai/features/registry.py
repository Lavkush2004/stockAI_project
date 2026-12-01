"""Feature registry with metadata for stockAI."""

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

import pandas as pd


class FeatureType(Enum):
    """Type of feature."""
    TECHNICAL = "technical"
    MOMENTUM = "momentum"
    TREND = "trend"
    VOLUME = "volume"
    MARKET = "market"
    LAG = "lag"
    PRICE_LEVEL = "price_level"


class FeatureDomain(Enum):
    """Domain/category of feature."""
    CLASSIFICATION = "classification"
    REGRESSION = "regression"
    BOTH = "both"


@dataclass
class FeatureMetadata:
    """Metadata for a single feature."""
    name: str
    feature_type: FeatureType
    domain: FeatureDomain
    description: str
    source_column: str  # Original column in raw data
    transformation: Optional[str] = None  # e.g., "rolling_mean_20", "pct_change"
    is_target: bool = False
    is_leakage_risk: bool = False
    importance_score: Optional[float] = None  # Filled after feature importance analysis
    correlation_with_target: Optional[float] = None
    notes: str = ""


class FeatureRegistry:
    """Registry of all features with metadata."""

    def __init__(self):
        self._features: dict[str, FeatureMetadata] = {}
        self._register_default_features()

    def _register_default_features(self):
        """Register all default features from config."""
        # Technical indicators
        self.register(FeatureMetadata(
            name="RSI",
            feature_type=FeatureType.TECHNICAL,
            domain=FeatureDomain.BOTH,
            description="Relative Strength Index (14-period)",
            source_column="RSI",
        ))
        self.register(FeatureMetadata(
            name="MACD",
            feature_type=FeatureType.TECHNICAL,
            domain=FeatureDomain.BOTH,
            description="MACD line (12, 26, 9)",
            source_column="MACD",
        ))
        self.register(FeatureMetadata(
            name="MACD_Signal",
            feature_type=FeatureType.TECHNICAL,
            domain=FeatureDomain.CLASSIFICATION,
            description="MACD signal line",
            source_column="MACD_Signal",
        ))
        self.register(FeatureMetadata(
            name="BB_Upper",
            feature_type=FeatureType.TECHNICAL,
            domain=FeatureDomain.CLASSIFICATION,
            description="Bollinger Band Upper (20, 2)",
            source_column="BB_Upper",
        ))
        self.register(FeatureMetadata(
            name="BB_Middle",
            feature_type=FeatureType.TECHNICAL,
            domain=FeatureDomain.CLASSIFICATION,
            description="Bollinger Band Middle (MA20)",
            source_column="BB_Middle",
        ))
        self.register(FeatureMetadata(
            name="BB_Lower",
            feature_type=FeatureType.TECHNICAL,
            domain=FeatureDomain.CLASSIFICATION,
            description="Bollinger Band Lower (20, 2)",
            source_column="BB_Lower",
        ))

        # Momentum
        self.register(FeatureMetadata(
            name="Daily_Return",
            feature_type=FeatureType.MOMENTUM,
            domain=FeatureDomain.BOTH,
            description="Daily percentage return",
            source_column="Daily_Return",
        ))
        self.register(FeatureMetadata(
            name="Open_Close_Diff",
            feature_type=FeatureType.MOMENTUM,
            domain=FeatureDomain.CLASSIFICATION,
            description="Open minus Close difference",
            source_column="Open_Close_Diff",
        ))
        self.register(FeatureMetadata(
            name="High_Low_Diff",
            feature_type=FeatureType.MOMENTUM,
            domain=FeatureDomain.BOTH,
            description="High minus Low range",
            source_column="High_Low_Diff",
        ))

        # Trend
        self.register(FeatureMetadata(
            name="MA_10",
            feature_type=FeatureType.TREND,
            domain=FeatureDomain.CLASSIFICATION,
            description="10-day Moving Average",
            source_column="MA_10",
        ))
        self.register(FeatureMetadata(
            name="MA_20",
            feature_type=FeatureType.TREND,
            domain=FeatureDomain.BOTH,
            description="20-day Moving Average",
            source_column="MA_20",
        ))
        self.register(FeatureMetadata(
            name="MA_50",
            feature_type=FeatureType.TREND,
            domain=FeatureDomain.CLASSIFICATION,
            description="50-day Moving Average",
            source_column="MA_50",
        ))

        # Lag features
        self.register(FeatureMetadata(
            name="Close_Lag_1",
            feature_type=FeatureType.LAG,
            domain=FeatureDomain.BOTH,
            description="Previous day close price",
            source_column="Close_Lag_1",
        ))
        self.register(FeatureMetadata(
            name="Close_Lag_5",
            feature_type=FeatureType.LAG,
            domain=FeatureDomain.BOTH,
            description="5-day lag close price",
            source_column="Close_Lag_5",
        ))
        self.register(FeatureMetadata(
            name="Close_Lag_10",
            feature_type=FeatureType.LAG,
            domain=FeatureDomain.CLASSIFICATION,
            description="10-day lag close price",
            source_column="Close_Lag_10",
        ))
        self.register(FeatureMetadata(
            name="Close_Lag_20",
            feature_type=FeatureType.LAG,
            domain=FeatureDomain.CLASSIFICATION,
            description="20-day lag close price",
            source_column="Close_Lag_20",
        ))

        # Volume
        self.register(FeatureMetadata(
            name="Volume_Change",
            feature_type=FeatureType.VOLUME,
            domain=FeatureDomain.CLASSIFICATION,
            description="Volume change percentage",
            source_column="Volume_Change",
        ))
        self.register(FeatureMetadata(
            name="Volume_MA",
            feature_type=FeatureType.VOLUME,
            domain=FeatureDomain.BOTH,
            description="Volume Moving Average",
            source_column="Volume_MA",
        ))

        # Market context
        self.register(FeatureMetadata(
            name="NIFTY_Return",
            feature_type=FeatureType.MARKET,
            domain=FeatureDomain.BOTH,
            description="NIFTY50 daily return",
            source_column="NIFTY_Return",
        ))
        self.register(FeatureMetadata(
            name="NIFTY_Volatility",
            feature_type=FeatureType.MARKET,
            domain=FeatureDomain.BOTH,
            description="NIFTY rolling volatility",
            source_column="NIFTY_Volatility",
        ))
        self.register(FeatureMetadata(
            name="NIFTY_Close",
            feature_type=FeatureType.MARKET,
            domain=FeatureDomain.REGRESSION,
            description="NIFTY50 index close",
            source_column="NIFTY_Close",
        ))
        self.register(FeatureMetadata(
            name="SP500",
            feature_type=FeatureType.MARKET,
            domain=FeatureDomain.BOTH,
            description="S&P 500 index",
            source_column="SP500",
        ))
        self.register(FeatureMetadata(
            name="NASDAQ",
            feature_type=FeatureType.MARKET,
            domain=FeatureDomain.CLASSIFICATION,
            description="NASDAQ index",
            source_column="NASDAQ",
        ))
        self.register(FeatureMetadata(
            name="VIX",
            feature_type=FeatureType.MARKET,
            domain=FeatureDomain.BOTH,
            description="Volatility Index (VIX)",
            source_column="VIX",
        ))
        self.register(FeatureMetadata(
            name="CRUDE_OIL",
            feature_type=FeatureType.MARKET,
            domain=FeatureDomain.CLASSIFICATION,
            description="Crude oil price",
            source_column="CRUDE_OIL",
        ))
        self.register(FeatureMetadata(
            name="GOLD",
            feature_type=FeatureType.MARKET,
            domain=FeatureDomain.CLASSIFICATION,
            description="Gold price",
            source_column="GOLD",
        ))

        # Price level (regression only)
        self.register(FeatureMetadata(
            name="Open_df",
            feature_type=FeatureType.PRICE_LEVEL,
            domain=FeatureDomain.REGRESSION,
            description="Open price",
            source_column="Open_df",
        ))
        self.register(FeatureMetadata(
            name="High_df",
            feature_type=FeatureType.PRICE_LEVEL,
            domain=FeatureDomain.REGRESSION,
            description="High price",
            source_column="High_df",
        ))
        self.register(FeatureMetadata(
            name="Low_df",
            feature_type=FeatureType.PRICE_LEVEL,
            domain=FeatureDomain.REGRESSION,
            description="Low price",
            source_column="Low_df",
        ))
        self.register(FeatureMetadata(
            name="Close_df",
            feature_type=FeatureType.PRICE_LEVEL,
            domain=FeatureDomain.BOTH,
            description="Close price",
            source_column="Close_df",
        ))
        self.register(FeatureMetadata(
            name="Adj Close",
            feature_type=FeatureType.PRICE_LEVEL,
            domain=FeatureDomain.REGRESSION,
            description="Adjusted close price",
            source_column="Adj Close",
        ))
        self.register(FeatureMetadata(
            name="SENSEX",
            feature_type=FeatureType.MARKET,
            domain=FeatureDomain.REGRESSION,
            description="BSE SENSEX index",
            source_column="SENSEX",
        ))

        # Targets
        self.register(FeatureMetadata(
            name="Target_Class",
            feature_type=FeatureType.TECHNICAL,
            domain=FeatureDomain.CLASSIFICATION,
            description="Target class: HOLD, BUY, SELL",
            source_column="Target_Class",
            is_target=True,
            is_leakage_risk=True,
        ))
        self.register(FeatureMetadata(
            name="Target_Price",
            feature_type=FeatureType.PRICE_LEVEL,
            domain=FeatureDomain.REGRESSION,
            description="Next day target price",
            source_column="Target_Price",
            is_target=True,
            is_leakage_risk=True,
        ))
        self.register(FeatureMetadata(
            name="Target_Return",
            feature_type=FeatureType.MOMENTUM,
            domain=FeatureDomain.BOTH,
            description="Next day target return %",
            source_column="Target_Return",
            is_target=True,
            is_leakage_risk=True,
        ))

    def register(self, metadata: FeatureMetadata):
        """Register a feature."""
        self._features[metadata.name] = metadata

    def get(self, name: str) -> Optional[FeatureMetadata]:
        """Get feature metadata by name."""
        return self._features.get(name)

    def get_all(self) -> dict[str, FeatureMetadata]:
        """Get all features."""
        return self._features.copy()

    def get_by_domain(self, domain: FeatureDomain) -> dict[str, FeatureMetadata]:
        """Get features by domain."""
        return {k: v for k, v in self._features.items() if v.domain == domain or v.domain == FeatureDomain.BOTH}

    def get_by_type(self, feature_type: FeatureType) -> dict[str, FeatureMetadata]:
        """Get features by type."""
        return {k: v for k, v in self._features.items() if v.feature_type == feature_type}

    def get_classification_features(self, reduced: bool = True) -> list[str]:
        """Get classification feature names."""
        if reduced:
            return [
                "RSI", "MACD",
                "Daily_Return", "High_Low_Diff",
                "Volume_MA",
                "NIFTY_Return", "NIFTY_Volatility", "VIX"
            ]
        return [k for k, v in self._features.items()
                if v.domain in (FeatureDomain.CLASSIFICATION, FeatureDomain.BOTH)
                and not v.is_target]

    def get_regression_features(self, reduced: bool = True) -> list[str]:
        """Get regression feature names."""
        if reduced:
            return [
                "Close_df",
                "RSI", "MACD",
                "MA_20",
                "Daily_Return", "High_Low_Diff",
                "Volume_MA",
                "Close_Lag_1", "Close_Lag_5",
                "NIFTY_Return", "NIFTY_Close", "SP500", "VIX"
            ]
        return [k for k, v in self._features.items()
                if v.domain in (FeatureDomain.REGRESSION, FeatureDomain.BOTH)
                and not v.is_target]

    def check_leakage(self, feature_names: list[str]) -> list[str]:
        """Check for leakage risk features in list."""
        return [f for f in feature_names if self._features.get(f, FeatureMetadata("", FeatureType.TECHNICAL, FeatureDomain.BOTH, "", "")).is_leakage_risk]

    def update_importance(self, name: str, score: float):
        """Update feature importance score."""
        if name in self._features:
            self._features[name].importance_score = score

    def update_correlation(self, name: str, corr: float):
        """Update correlation with target."""
        if name in self._features:
            self._features[name].correlation_with_target = corr

    def to_dataframe(self) -> pd.DataFrame:
        """Export registry as DataFrame."""
        rows = []
        for name, meta in self._features.items():
            rows.append({
                "name": name,
                "type": meta.feature_type.value,
                "domain": meta.domain.value,
                "description": meta.description,
                "source_column": meta.source_column,
                "transformation": meta.transformation,
                "is_target": meta.is_target,
                "is_leakage_risk": meta.is_leakage_risk,
                "importance_score": meta.importance_score,
                "correlation_with_target": meta.correlation_with_target,
                "notes": meta.notes,
            })
        return pd.DataFrame(rows)


# Global registry instance
_registry: FeatureRegistry | None = None


def get_registry() -> FeatureRegistry:
    """Get global feature registry."""
    global _registry
    if _registry is None:
        _registry = FeatureRegistry()
    return _registry