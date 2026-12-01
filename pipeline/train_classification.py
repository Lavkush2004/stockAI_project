#!/usr/bin/env python3
"""
Classification Training Pipeline
Complete pipeline for training classification models.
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
from features.classification import ClassificationFeatureEngineer
from models.classification.tuning import tune_all_models, select_best_model
from models.classification.calibration import calibrate_model, evaluate_calibration, plot_calibration_curves
from evaluation.shap_analysis import run_shap_analysis
from models.base import save_model_with_metadata, ModelMetadata

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def main(config_path: str = "config/settings.yaml",
         output_dir: str = "models/classification",
         run_shap: bool = True):
    """Run complete classification training pipeline."""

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
    logger.info("Preparing classification features...")
    feature_engineer = ClassificationFeatureEngineer(config_path)
    X_train, y_train = feature_engineer.prepare(train_df)
    X_val, y_val = feature_engineer.prepare(val_df)
    X_test, y_test = feature_engineer.prepare(test_df)

    logger.info(f"Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")

    # 4. Tune all models
    logger.info("Tuning classification models...")
    results = tune_all_models(X_train, y_train, config_path)

    # 5. Select best model
    logger.info("Selecting best model...")
    best_name, best_estimator, best_details = select_best_model(results, config_path)

    # 6. Evaluate on test set
    logger.info("Evaluating on test set...")
    from models.classification.tuning import ClassificationTuner
    tuner = ClassificationTuner(config_path)
    test_metrics = tuner.evaluate_on_test(best_estimator, X_test, y_test)
    logger.info(f"Test metrics: {test_metrics}")

    # 7. Calibrate probabilities
    logger.info("Calibrating probabilities...")
    # Extract the best model component from the pipeline
    model_component = best_estimator.named_steps['model'] if hasattr(best_estimator, 'named_steps') else best_estimator

    # Re-train a fresh model on the full training data with best parameters
    # This avoids multiprocessing pickle issues with the imblearn pipeline
    logger.info("Re-training best model on full training data for calibration...")
    from models.classification.xgboost_clf import XGBoostClassifier
    from models.classification.knn_clf import KNNClassifier
    from models.classification.catboost_clf import CatBoostClassifier

    model_map = {
        'xgboost': XGBoostClassifier,
        'knn': KNNClassifier,
        'catboost': CatBoostClassifier
    }

    ModelClass = model_map[best_name]
    best_params = best_details['cv_results']['best_params']
    # Remove 'model__' prefix from params
    clean_params = {k.replace('model__', ''): v for k, v in best_params.items()}

    fresh_model = ModelClass(clean_params)
    fresh_model.fit(X_train, y_train, X_val, y_val)

    # Now calibrate the fresh model (use 'prefit' since model is already trained)
    calibrated_model, calibrator = calibrate_model(
        fresh_model,
        X_val, y_val,
        method=config['classification']['calibration']['method'],
        cv='prefit'
    )

    # Replace the model component in the best_estimator with the freshly trained one
    if hasattr(best_estimator, 'named_steps'):
        best_estimator.named_steps['model'] = fresh_model

    # Evaluate calibration
    cal_metrics = evaluate_calibration(calibrated_model, X_test, y_test)
    logger.info(f"Calibration metrics: {cal_metrics}")

    # Plot calibration curves
    plot_calibration_curves(calibrator, X_test, y_test, output_path / 'calibration_curves.png')

    # 8. SHAP Analysis
    if run_shap:
        logger.info("Running SHAP analysis...")
        shap_dir = output_path / 'shap'
        analyzer = run_shap_analysis(
            calibrated_model, X_test, shap_dir,
            model_type='tree' if best_name in ['xgboost', 'catboost'] else 'kernel',
            class_names=['HOLD', 'BUY', 'SELL'],
            sample_size=config['classification']['shap']['sample_size']
        )

    # 9. Save everything
    logger.info("Saving models and artifacts...")

    # Save best model (uncalibrated) - save the model component, not the full pipeline
    model_component = best_estimator.named_steps['model'] if hasattr(best_estimator, 'named_steps') else best_estimator
    model_metadata = ModelMetadata(best_name, 'classification')
    model_metadata.training_date = pd.Timestamp.now()
    model_metadata.training_duration_seconds = time.time() - start_time
    model_metadata.data_shape = (len(train_df), len(X_train.columns))
    model_metadata.feature_names = X_train.columns.tolist()
    model_metadata.hyperparameters = model_component.get_params()
    model_metadata.cv_scores = best_details['cv_results']['cv_scores']
    model_metadata.best_params = best_details['cv_results']['best_params']
    model_metadata.metrics = test_metrics
    model_metadata.calibration_info = cal_metrics

    if run_shap:
        model_metadata.feature_importance = analyzer.get_feature_importance()['mean_abs_shap'].values
        model_metadata.shap_values = 'saved_in_shap_dir'

    save_model_with_metadata(
        model_component,
        model_metadata,
        output_path / best_name
    )

    # Save calibrated model
    cal_metadata = ModelMetadata(f"{best_name}_calibrated", 'classification')
    cal_metadata.training_date = pd.Timestamp.now()
    cal_metadata.training_duration_seconds = time.time() - start_time
    cal_metadata.data_shape = (len(train_df), len(X_train.columns))
    cal_metadata.feature_names = X_train.columns.tolist()
    cal_metadata.metrics = {**test_metrics, **cal_metrics}

    save_model_with_metadata(calibrated_model, cal_metadata, output_path / f"{best_name}_calibrated")

    # Save calibrator
    joblib.dump(calibrator, output_path / f"{best_name}_calibrator.joblib")

    # Save feature engineer config
    joblib.dump(feature_engineer, output_path / 'feature_engineer.joblib')

    # Save all results summary
    summary = {
        'best_model': best_name,
        'test_metrics': test_metrics,
        'calibration_metrics': cal_metrics,
        'cv_results': {name: res['cv_results']['cv_scores'] for name, res in results.items()},
        'selection_details': best_details,
        'training_time_seconds': time.time() - start_time,
        'split_info': splits['split_info']
    }

    with open(output_path / 'training_summary.json', 'w') as f:
        json.dump(summary, f, indent=2, default=str)

    logger.info(f"Classification training complete! Best model: {best_name}")
    logger.info(f"Results saved to {output_path}")

    return best_name, calibrated_model, summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train classification models')
    parser.add_argument('--config', default='config/settings.yaml', help='Config file path')
    parser.add_argument('--output', default='models/classification', help='Output directory')
    parser.add_argument('--no-shap', action='store_true', help='Skip SHAP analysis')

    args = parser.parse_args()

    main(args.config, args.output, not args.no_shap)