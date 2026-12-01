#!/usr/bin/env python3
"""
Regression Training Pipeline
Complete pipeline for training regression models.
"""

import sys
import argparse
import logging
import time
from pathlib import Path
import yaml
import json
import joblib

import pandas as pd
import numpy as np

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from data.loader import load_and_validate, DataLoader
from data.splitter import ChronologicalSplitter
from features.classification import RegressionFeatureEngineer
from models.regression.tuning import tune_all_models, select_best_model
from models.regression.intervals import create_interval_method, evaluate_intervals
from models.base import save_model_with_metadata, ModelMetadata

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def main(config_path: str = "config/settings.yaml",
         output_dir: str = "models/regression"):
    """Run complete regression training pipeline."""

    start_time = time.time()
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Load config
    with open(config_path) as f:
        config = yaml.safe_load(f)

    # 1. Load and validate data
    logger.info("Loading data...")
    df, checks = load_and_validate(config_path)
    logger.info(f"Data loaded: {len(df)} rows")

    # 2. Chronological split
    logger.info("Splitting data chronologically...")
    splitter = ChronologicalSplitter(config_path)
    splits = splitter.split(df)
    train_df = splits['train']
    val_df = splits['val']
    test_df = splits['test']

    # Save split info
    with open(output_path / 'split_info.json', 'w') as f:
        json.dump({k: v for k, v in splits['split_info'].items() if k != 'ratios'}, f, indent=2, default=str)

    # 3. Prepare features
    logger.info("Preparing regression features...")
    feature_engineer = RegressionFeatureEngineer(config_path)
    X_train, y_train = feature_engineer.prepare(train_df)
    X_val, y_val = feature_engineer.prepare(val_df)
    X_test, y_test = feature_engineer.prepare(test_df)

    logger.info(f"Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")

    # 4. Tune all models
    logger.info("Tuning regression models...")
    results = tune_all_models(X_train, y_train, config_path)

    # 5. Select best model
    logger.info("Selecting best model...")
    best_name, best_estimator, best_details = select_best_model(results, config_path)

    # 6. Evaluate on test set
    logger.info("Evaluating on test set...")
    from models.regression.tuning import RegressionTuner
    tuner = RegressionTuner(config_path)
    test_metrics = tuner.evaluate_on_test(best_estimator, X_test, y_test)
    logger.info(f"Test metrics: {test_metrics}")

    # 7. Refit best model on full training data with quantiles (for XGBoost)
    logger.info("Refitting best model on full training data...")
    if best_name == 'xgboost':
        from models.regression.xgboost_reg import XGBoostRegressor
        best_params = best_details['cv_results']['best_params']
        clean_params = {k.replace('regressor__', ''): v for k, v in best_params.items()}
        best_estimator = XGBoostRegressor(clean_params)
        best_estimator.fit(X_train, y_train, X_val, y_val, fit_quantiles=True)
    else:
        # For other models, refit on full training data
        best_estimator.fit(X_train, y_train, X_val, y_val)

    # 8. Evaluate on test set (with refitted model)
    logger.info("Evaluating refitted model on test set...")
    from models.regression.tuning import RegressionTuner
    tuner = RegressionTuner(config_path)
    test_metrics = tuner.evaluate_on_test(best_estimator, X_test, y_test)
    logger.info(f"Test metrics: {test_metrics}")

    # 9. Fit prediction intervals
    logger.info("Fitting prediction intervals...")
    interval_method_name = config['regression']['prediction_intervals']['method']
    confidence = config['regression']['prediction_intervals']['confidence_level']
    alpha = 1 - confidence

    if best_name == 'xgboost':
        # XGBoost has built-in quantile models
        interval_method = create_interval_method('quantile')
    else:
        interval_method = create_interval_method(interval_method_name)

    interval_method.fit(best_estimator, X_train, y_train)

    # Evaluate intervals on test
    lower, upper = interval_method.predict_interval(best_estimator, X_test, alpha)
    interval_metrics = evaluate_intervals(y_test.values, best_estimator.predict(X_test), lower, upper, alpha)
    logger.info(f"Interval metrics: {interval_metrics}")

    # 8. Save everything
    logger.info("Saving models and artifacts...")

    # Save best model
    model_metadata = ModelMetadata(best_name, 'regression')
    model_metadata.training_date = pd.Timestamp.now()
    model_metadata.training_duration_seconds = time.time() - start_time
    model_metadata.data_shape = (len(train_df), len(X_train.columns))
    model_metadata.feature_names = X_train.columns.tolist()
    model_metadata.hyperparameters = best_estimator.get_params()
    model_metadata.cv_scores = best_details['cv_results']['cv_scores']
    model_metadata.best_params = best_details['cv_results']['best_params']
    model_metadata.metrics = {**test_metrics, **interval_metrics}

    save_model_with_metadata(best_estimator, model_metadata, output_path / best_name)

    # Save interval method
    joblib.dump(interval_method, output_path / f"{best_name}_intervals.joblib")

    # Save feature engineer config
    joblib.dump(feature_engineer, output_path / 'feature_engineer.joblib')

    # Save all results summary
    summary = {
        'best_model': best_name,
        'test_metrics': test_metrics,
        'interval_metrics': interval_metrics,
        'cv_results': {name: res['cv_results']['cv_scores'] for name, res in results.items()},
        'selection_details': best_details,
        'training_time_seconds': time.time() - start_time,
        'split_info': splits['split_info']
    }

    with open(output_path / 'training_summary.json', 'w') as f:
        json.dump(summary, f, indent=2, default=str)

    logger.info(f"Regression training complete! Best model: {best_name}")
    logger.info(f"Results saved to {output_path}")

    return best_name, best_estimator, summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train regression models')
    parser.add_argument('--config', default='config/settings.yaml', help='Config file path')
    parser.add_argument('--output', default='models/regression', help='Output directory')

    args = parser.parse_args()

    main(args.config, args.output)