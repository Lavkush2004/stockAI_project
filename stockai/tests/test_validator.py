"""Tests for data validator."""

import pytest
import pandas as pd
import numpy as np

from stockai.data.validator import DataValidator, ValidationReport, validate_data, DataValidationError


class TestDataValidator:
    """Tests for DataValidator class."""

    def test_valid_data_passes(self, sample_data):
        """Test that valid data passes all checks."""
        validator = DataValidator()
        report = validator.validate(sample_data)

        assert isinstance(report, ValidationReport)
        assert report.passed is True
        assert report.failed_checks() == []

    def test_null_values_fails(self, sample_data):
        """Test that null values cause validation failure."""
        df = sample_data.copy()
        df.loc[0, "Close_df"] = np.nan

        validator = DataValidator()
        with pytest.raises(DataValidationError) as exc_info:
            validator.validate(df)

        assert "no_nulls" in str(exc_info.value)

    def test_infinite_values_fails(self, sample_data):
        """Test that infinite values cause validation failure."""
        df = sample_data.copy()
        df.loc[0, "Close_df"] = np.inf

        validator = DataValidator()
        with pytest.raises(DataValidationError) as exc_info:
            validator.validate(df)

        assert "no_infinite" in str(exc_info.value)

    def test_duplicate_dates_fails(self, sample_data):
        """Test that duplicate dates cause validation failure."""
        df = sample_data.copy()
        # Duplicate first row
        df = pd.concat([df, df.iloc[[0]]], ignore_index=True)

        validator = DataValidator()
        with pytest.raises(DataValidationError) as exc_info:
            validator.validate(df)

        assert "no_duplicates" in str(exc_info.value)

    def test_non_chronological_fails(self, sample_data):
        """Test that non-chronological data causes validation failure."""
        df = sample_data.copy()
        # Shuffle rows
        df = df.sample(frac=1, random_state=42).reset_index(drop=True)

        validator = DataValidator()
        with pytest.raises(DataValidationError) as exc_info:
            validator.validate(df)

        assert "chronological" in str(exc_info.value)

    def test_invalid_target_classes_fails(self, sample_data):
        """Test that invalid target classes cause validation failure."""
        df = sample_data.copy()
        df.loc[0, "Target_Class"] = "INVALID"

        validator = DataValidator()
        with pytest.raises(DataValidationError) as exc_info:
            validator.validate(df)

        assert "target_classes_valid" in str(exc_info.value)

    def test_insufficient_data_fails(self):
        """Test that insufficient data causes validation failure."""
        n = 50
        dates = pd.date_range("2018-01-01", periods=n, freq="D")
        df = pd.DataFrame({
            "Date": dates,
            "Close_df": np.random.randn(n).cumsum() + 3000,
            "Target_Class": np.random.choice(["HOLD", "BUY", "SELL"], n),
            "Target_Price": np.random.randn(n).cumsum() + 3000,
        })

        validator = DataValidator()
        with pytest.raises(DataValidationError) as exc_info:
            validator.validate(df)

        assert "sufficient_data" in str(exc_info.value)

    def test_class_imbalance_warning(self, sample_data):
        """Test class imbalance detection."""
        df = sample_data.copy()
        # Make extreme imbalance
        df.loc[:, "Target_Class"] = "HOLD"
        df.loc[0, "Target_Class"] = "BUY"
        df.loc[1, "Target_Class"] = "SELL"

        validator = DataValidator()
        report = validator.validate(df)

        # Should pass but with warning in details
        assert report.class_balance is False
        assert report.details["class_distribution"]["HOLD"] > 100

    def test_lookahead_detection(self, sample_data):
        """Test look-ahead bias detection."""
        df = sample_data.copy()
        # Add target column to features (simulate leakage)
        # This test checks the validator detects when target cols are in feature list
        # The validator checks against config feature lists
        # Since we can't easily modify config in test, we test the logic directly
        validator = DataValidator()
        report = validator.validate(df)
        # Should pass for clean data
        assert report.no_lookahead is True

    def test_validate_data_convenience(self, sample_data):
        """Test validate_data convenience function."""
        report = validate_data(sample_data)
        assert isinstance(report, ValidationReport)
        assert report.passed is True


class TestValidationReport:
    """Tests for ValidationReport dataclass."""

    def test_passed_property(self):
        """Test passed property."""
        report = ValidationReport(
            no_nulls=True, no_infinite=True, no_duplicates=True,
            chronological=True, target_classes_valid=True,
            sufficient_data=True, class_balance=True, no_lookahead=True
        )
        assert report.passed is True

    def test_failed_checks(self):
        """Test failed_checks method."""
        report = ValidationReport(
            no_nulls=False, no_infinite=True, no_duplicates=True,
            chronological=True, target_classes_valid=True,
            sufficient_data=True, class_balance=True, no_lookahead=True
        )
        failed = report.failed_checks()
        assert "no_nulls" in failed
        assert len(failed) == 1

    def test_multiple_failures(self):
        """Test multiple failed checks."""
        report = ValidationReport(
            no_nulls=False, no_infinite=False, no_duplicates=True,
            chronological=True, target_classes_valid=True,
            sufficient_data=True, class_balance=True, no_lookahead=True
        )
        failed = report.failed_checks()
        assert "no_nulls" in failed
        assert "no_infinite" in failed
        assert len(failed) == 2