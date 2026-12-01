#!/usr/bin/env python
"""Train all models for stockAI."""

import sys
import logging
from pathlib import Path

project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

import pandas as pd

from stockai.data.loader import load_data
from stockai.data.splitter import DataSplitter
from stockai.data.validator import validate_data
from stockai.features.classification import ClassificationFeatureEngineer
from stockai.features.regression import RegressionFeatureEngineer
from stockai.config import load_settings

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def main():
    """Main training pipeline."""
    settings = load_settings()

    # 1. Load and validate data
    logger.info("Loading data...")
    df = load_data(settings.data.path)

    logger.info("Validating data...")
    validate_data(df)

    # 2. Chronological split
    logger.info("Splitting data chronologically...")
    splitter = DataSplitter()
    splits = splitter.split(df)

    logger.info(f"Train: {len(splits.train)}, Val: {len(splits.val)}, Test: {len(splits.test)}")
    logger.info(f"Train dates: {splits.train_dates[0].date()} to {splits.train_dates[1].date()}")
    logger.info(f"Val dates: {splits.val_dates[0].date()} to {splits.val_dates[1].date()}")
    logger.info(f"Test dates: {splits.test_dates[0].date()} to {splits.test_dates[1].date()}")

    # 3. Feature engineering
    logger.info("Engineering classification features...")
    clf_engineer = ClassificationFeatureEngineer(use_reduced=True)
    X_train_clf = clf_engineer.fit_transform(splits.train)
    y_train_clf = clf_engineer.get_target(splits.train)
    X_val_clf = clf_engineer.transform(splits.val)
    y_val_clf = clf_engineer.get_target(splits.val)
    X_test_clf = clf_engineer.transform(splits.test)
    y_test_clf = clf_engineer.get_target(splits.test)

    logger.info(f"Classification features: {X_train_clf.shape[1]}")
    logger.info(f"Train: {X_train_clf.shape}, Val: {X_val_clf.shape}, Test: {X_test_clf.shape}")

    logger.info("Engineering regression features...")
    reg_engineer = RegressionFeatureEngineer(use_reduced=True)
    X_train_reg = reg_engineer.fit_transform(splits.train)
    y_train_reg = reg_engineer.get_target(splits.train)
    X_val_reg = reg_engineer.transform(splits.val)
    y_val_reg = reg_engineer.get_target(splits.val)
    X_test_reg = reg_engineer.transform(splits.test)
    y_test_reg = reg_engineer.get_target(splits.test)

    logger.info(f"Regression features: {X_train_reg.shape[1]}")
    logger.info(f"Train: {X_train_reg.shape}, Val: {X_val_reg.shape}, Test: {X_test_reg.shape}")

    # 4. Train models (TODO: Implement model training)
    logger.info("Model training not yet implemented - see models/ package")
    logger.info("Next steps:")
    logger.info("  1. Implement classification models in models/classification/")
    logger.info("  2. Implement regression models in models/regression/")
    logger.info("  3. Run hyperparameter tuning with RandomizedSearchCV")
    logger.info("  4. Evaluate on validation set")
    logger.info("  5. Run SHAP analysis and calibration")

    # Save splits for later use
    output_dir = Path("artifacts/splits")
    output_dir.mkdir(parents=True, exist_ok=True)
    splits.train.to_parquet(output_dir / "train.parquet")
    splits.val.to_parquet(output_dir / "val.parquet")
    splits.test.to_parquet(output_dir / "test.parquet")
    logger.info(f"Saved splits to {output_dir}")

    logger.info("Training pipeline setup complete!")


if __name__ == "__main__":
    main()