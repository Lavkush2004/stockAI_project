"""Tests for feature engineering."""

import pytest
import pandas as pd
import numpy as np

from stockai.features.classification import (
    ClassificationFeatureEngineer,
    get_classification_features,
    CLASSIFICATION_FEATURES_REDUCED,
    CLASSIFICATION_FEATURES_FULL,
)
from stockai.features.regression import (
    RegressionFeatureEngineer,
    get_regression_features,
    REGRESSION_FEATURES_REDUCED,
    REGRESSION_FEATURES_FULL,
)
from stockai.features.registry import (
    FeatureRegistry,
    FeatureMetadata,
    FeatureType,
    FeatureDomain,
    get_registry,
)


class TestClassificationFeatures:
    """Tests for classification feature engineering."""

    def test_get_classification_features_reduced(self):
        """Test getting reduced feature list."""
        features = get_classification_features(use_reduced=True)
        assert features == CLASSIFICATION_FEATURES_REDUCED
        assert len(features) == 8

    def test_get_classification_features_full(self):
        """Test getting full feature list."""
        features = get_classification_features(use_reduced=False)
        assert features == CLASSIFICATION_FEATURES_FULL
        assert len(features) == 24

    def test_classification_engineer_fit_transform(self, sample_data):
        """Test fit_transform on classification features."""
        engineer = ClassificationFeatureEngineer(use_reduced=True)
        X = engineer.fit_transform(sample_data)

        assert isinstance(X, pd.DataFrame)
        assert list(X.columns) == CLASSIFICATION_FEATURES_REDUCED
        assert len(X) == len(sample_data)

    def test_classification_engineer_target_not_in_features(self, sample_data):
        """Test that target column is not in features."""
        engineer = ClassificationFeatureEngineer(use_reduced=True)
        engineer.fit(sample_data)

        assert "Target_Class" not in engineer.get_feature_names()
        assert "Target_Price" not in engineer.get_feature_names()
        assert "Target_Return" not in engineer.get_feature_names()

    def test_classification_engineer_get_target(self, sample_data):
        """Test extracting target variable."""
        engineer = ClassificationFeatureEngineer(use_reduced=True)
        y = engineer.get_target(sample_data)

        assert isinstance(y, pd.Series)
        assert y.name == "Target_Class"
        assert len(y) == len(sample_data)
        assert set(y.unique()).issubset({"HOLD", "BUY", "SELL"})

    def test_classification_engineer_missing_features(self, sample_data):
        """Test error when features missing."""
        df = sample_data.drop(columns=["RSI", "MACD"])
        engineer = ClassificationFeatureEngineer(use_reduced=True)

        with pytest.raises(ValueError) as exc_info:
            engineer.fit(df)

        assert "Missing features" in str(exc_info.value)

    def test_classification_full_features(self, sample_data):
        """Test full feature set."""
        engineer = ClassificationFeatureEngineer(use_reduced=False)
        X = engineer.fit_transform(sample_data)

        assert list(X.columns) == CLASSIFICATION_FEATURES_FULL
        assert len(X.columns) == 24


class TestRegressionFeatures:
    """Tests for regression feature engineering."""

    def test_get_regression_features_reduced(self):
        """Test getting reduced feature list."""
        features = get_regression_features(use_reduced=True)
        assert features == REGRESSION_FEATURES_REDUCED
        assert len(features) == 13

    def test_get_regression_features_full(self):
        """Test getting full feature list."""
        features = get_regression_features(use_reduced=False)
        assert features == REGRESSION_FEATURES_FULL
        assert len(features) == 31

    def test_regression_engineer_fit_transform(self, sample_data):
        """Test fit_transform on regression features."""
        engineer = RegressionFeatureEngineer(use_reduced=True)
        X = engineer.fit_transform(sample_data)

        assert isinstance(X, pd.DataFrame)
        assert list(X.columns) == REGRESSION_FEATURES_REDUCED
        assert len(X) == len(sample_data)

    def test_regression_engineer_targets_not_in_features(self, sample_data):
        """Test that target columns are not in features."""
        engineer = RegressionFeatureEngineer(use_reduced=True)
        engineer.fit(sample_data)

        assert "Target_Price" not in engineer.get_feature_names()
        assert "Target_Class" not in engineer.get_feature_names()
        assert "Target_Return" not in engineer.get_feature_names()

    def test_regression_engineer_get_target(self, sample_data):
        """Test extracting target variable."""
        engineer = RegressionFeatureEngineer(use_reduced=True)
        y = engineer.get_target(sample_data)

        assert isinstance(y, pd.Series)
        assert y.name == "Target_Price"
        assert len(y) == len(sample_data)

    def test_regression_full_features(self, sample_data):
        """Test full feature set."""
        engineer = RegressionFeatureEngineer(use_reduced=False)
        X = engineer.fit_transform(sample_data)

        assert list(X.columns) == REGRESSION_FEATURES_FULL
        assert len(X.columns) == 31


class TestFeatureRegistry:
    """Tests for FeatureRegistry."""

    def test_registry_singleton(self):
        """Test registry is singleton."""
        reg1 = get_registry()
        reg2 = get_registry()
        assert reg1 is reg2

    def test_get_feature_metadata(self):
        """Test getting feature metadata."""
        registry = get_registry()
        meta = registry.get("RSI")

        assert meta is not None
        assert meta.name == "RSI"
        assert meta.feature_type == FeatureType.TECHNICAL
        assert meta.domain == FeatureDomain.BOTH

    def test_get_classification_features(self):
        """Test getting classification features from registry."""
        registry = get_registry()
        features = registry.get_classification_features(reduced=True)

        assert "RSI" in features
        assert "MACD" in features
        assert len(features) == 8

    def test_get_regression_features(self):
        """Test getting regression features from registry."""
        registry = get_registry()
        features = registry.get_regression_features(reduced=True)

        assert "Close_df" in features
        assert "RSI" in features
        assert len(features) == 13

    def test_check_leakage(self):
        """Test leakage detection."""
        registry = get_registry()
        leakage = registry.check_leakage(["RSI", "Target_Class", "MACD", "Target_Price"])

        assert "Target_Class" in leakage
        assert "Target_Price" in leakage
        assert "RSI" not in leakage

    def test_update_importance(self):
        """Test updating importance scores."""
        registry = get_registry()
        registry.update_importance("RSI", 0.85)

        meta = registry.get("RSI")
        assert meta.importance_score == 0.85

    def test_to_dataframe(self):
        """Test exporting registry as DataFrame."""
        registry = get_registry()
        df = registry.to_dataframe()

        assert isinstance(df, pd.DataFrame)
        assert len(df) > 30  # All registered features
        assert "name" in df.columns
        assert "type" in df.columns
        assert "domain" in df.columns
        assert "is_target" in df.columns
        assert "is_leakage_risk" in df.columns

    def test_feature_metadata_creation(self):
        """Test creating FeatureMetadata."""
        meta = FeatureMetadata(
            name="TEST_FEATURE",
            feature_type=FeatureType.TECHNICAL,
            domain=FeatureDomain.CLASSIFICATION,
            description="Test feature",
            source_column="TEST_FEATURE",
        )
        assert meta.name == "TEST_FEATURE"
        assert meta.is_target is False
        assert meta.is_leakage_risk is False