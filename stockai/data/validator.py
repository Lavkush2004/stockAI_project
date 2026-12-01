"""Data validation module for stockAI."""

import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from stockai.config import get_settings

logger = logging.getLogger(__name__)


@dataclass
class ValidationReport:
    """Report of data validation checks."""
    no_nulls: bool
    no_infinite: bool
    no_duplicates: bool
    chronological: bool
    target_classes_valid: bool
    sufficient_data: bool
    class_balance: bool
    no_lookahead: bool
    details: dict = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        """Check if all validations passed."""
        return all([
            self.no_nulls,
            self.no_infinite,
            self.no_duplicates,
            self.chronological,
            self.target_classes_valid,
            self.sufficient_data,
            self.no_lookahead,
        ])

    def failed_checks(self) -> list[str]:
        """Get list of failed check names."""
        checks = {
            "no_nulls": self.no_nulls,
            "no_infinite": self.no_infinite,
            "no_duplicates": self.no_duplicates,
            "chronological": self.chronological,
            "target_classes_valid": self.target_classes_valid,
            "sufficient_data": self.sufficient_data,
            "no_lookahead": self.no_lookahead,
        }
        return [k for k, v in checks.items() if not v]


class DataValidationError(Exception):
    """Raised when data validation fails."""
    pass


class DataValidator:
    """Validate data quality and integrity."""

    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize DataValidator.

        Args:
            config_path: Optional path to config file.
        """
        self.settings = get_settings() if config_path is None else None

    def validate(self, df: pd.DataFrame) -> ValidationReport:
        """
        Run all validation checks on DataFrame.

        Args:
            df: DataFrame to validate.

        Returns:
            ValidationReport with results.
        """
        settings = self.settings
        date_col = settings.data.date_column
        target_class_col = settings.data.target_class_column
        target_price_col = settings.data.target_price_column

        checks = {}
        details = {}

        # 1. No null values
        null_count = df.isnull().sum().sum()
        checks["no_nulls"] = null_count == 0
        details["null_counts"] = df.isnull().sum().to_dict()
        if not checks["no_nulls"]:
            logger.warning(f"Found {null_count} null values")

        # 2. No infinite values
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        inf_count = np.isinf(df[numeric_cols]).sum().sum()
        checks["no_infinite"] = inf_count == 0
        details["infinite_counts"] = np.isinf(df[numeric_cols]).sum().to_dict()
        if not checks["no_infinite"]:
            logger.warning(f"Found {inf_count} infinite values")

        # 3. No duplicate dates
        dup_count = df.duplicated(subset=[date_col]).sum()
        checks["no_duplicates"] = dup_count == 0
        details["duplicate_dates"] = int(dup_count)
        if not checks["no_duplicates"]:
            logger.warning(f"Found {dup_count} duplicate dates")

        # 4. Chronological order
        checks["chronological"] = df[date_col].is_monotonic_increasing
        details["date_range"] = (df[date_col].min(), df[date_col].max())
        if not checks["chronological"]:
            logger.warning("Data not in chronological order")

        # 5. Target classes valid
        valid_classes = {"HOLD", "BUY", "SELL"}
        actual_classes = set(df[target_class_col].unique())
        checks["target_classes_valid"] = actual_classes.issubset(valid_classes)
        details["target_classes"] = list(actual_classes)
        if not checks["target_classes_valid"]:
            logger.warning(f"Invalid target classes: {actual_classes - valid_classes}")

        # 6. Sufficient data
        checks["sufficient_data"] = len(df) > 100
        details["row_count"] = len(df)
        if not checks["sufficient_data"]:
            logger.warning(f"Insufficient data: {len(df)} rows")

        # 7. Class balance (each class > 10 samples)
        class_counts = df[target_class_col].value_counts()
        min_class_count = class_counts.min()
        checks["class_balance"] = bool(min_class_count > 10)
        details["class_distribution"] = class_counts.to_dict()
        if not checks["class_balance"]:
            logger.warning(f"Class imbalance detected: min class count = {min_class_count}")

        # 8. No look-ahead bias (target columns not in features)
        feature_cols = self._get_feature_columns()
        target_cols = {target_class_col, target_price_col, settings.data.target_return_column}
        lookahead_cols = target_cols.intersection(set(feature_cols))
        checks["no_lookahead"] = len(lookahead_cols) == 0
        details["lookahead_columns"] = list(lookahead_cols)
        if not checks["no_lookahead"]:
            logger.error(f"Look-ahead bias detected: target columns in features: {lookahead_cols}")

        report = ValidationReport(
            no_nulls=checks["no_nulls"],
            no_infinite=checks["no_infinite"],
            no_duplicates=checks["no_duplicates"],
            chronological=checks["chronological"],
            target_classes_valid=checks["target_classes_valid"],
            sufficient_data=checks["sufficient_data"],
            class_balance=checks["class_balance"],
            no_lookahead=checks["no_lookahead"],
            details=details,
        )

        if not report.passed:
            failed = report.failed_checks()
            logger.error(f"Validation failed: {failed}")
            raise DataValidationError(f"Failed checks: {failed}")

        logger.info("All validation checks passed")
        return report

    def _get_feature_columns(self) -> list[str]:
        """Get list of feature columns from config."""
        return (
            self.settings.features.classification +
            self.settings.features.regression
        )


def validate_data(df: pd.DataFrame) -> ValidationReport:
    """
    Convenience function to validate data.

    Args:
        df: DataFrame to validate.

    Returns:
        ValidationReport with results.
    """
    validator = DataValidator()
    return validator.validate(df)
