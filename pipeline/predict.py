#!/usr/bin/env python3
"""
Unified Prediction Pipeline
Load trained models and make predictions on new data.
"""

import sys
import argparse
import logging
from pathlib import Path
import yaml
import json
import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from data.loader import DataLoader
from features.classification import ClassificationFeatureEngineer, RegressionFeatureEngineer
from models.base import load_model_with_metadata, BaseClassifier, BaseRegressor

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class StockPredictor:
    """Unified predictor for classification and regression."""

    def __init__(self, cls_model_dir: str, reg_model_dir: str, config_path: str = "config/settings.yaml"):
        self.config_path = config_path

        # Load classification model
        self.cls_model, self.cls_meta = self._load_latest_model(cls_model_dir, 'classification')
        self.cls_feature_engineer = joblib.load(Path(cls_model_dir) / 'feature_engineer.joblib')
        self.cls_calibrator = joblib.load(Path(cls_model_dir) / f"{self.cls_meta.model_name}_calibrator.joblib")

        # Load regression model
        self.reg_model, self.reg_meta = self._load_latest_model(reg_model_dir, 'regression')
        self.reg_feature_engineer = joblib.load(Path(reg_model_dir) / 'feature_engineer.joblib')
        self.reg_intervals = joblib.load(Path(reg_model_dir) / f"{self.reg_meta.model_name}_intervals.joblib")

        logger.info(f"Loaded classification model: {self.cls_meta.model_name}")
        logger.info(f"Loaded regression model: {self.reg_meta.model_name}")

    def _load_latest_model(self, model_dir: str, task_type: str):
        """Load the best model from directory."""
        model_dir = Path(model_dir)

        # Find model directories (not files)
        model_dirs = [d for d in model_dir.iterdir() if d.is_dir() and not d.name.startswith('.')]
        if not model_dirs:
            raise ValueError(f"No models found in {model_dir}")

        # Prefer calibrated for classification, main for regression
        if task_type == 'classification':
            cal_dirs = [d for d in model_dirs if 'calibrated' in d.name]
            if cal_dirs:
                model_path = cal_dirs[0]
            else:
                model_path = model_dirs[0]
        else:
            # Prefer non-interval models
            main_dirs = [d for d in model_dirs if 'interval' not in d.name and 'calibrated' not in d.name]
            model_path = main_dirs[0] if main_dirs else model_dirs[0]

        # Determine model class from metadata
        import json
        with open(model_path / f"{model_path.name}_metadata.json") as f:
            meta = json.load(f)

        if meta['task_type'] == 'classification':
            from models.classification.xgboost_clf import XGBoostClassifier
            from models.classification.knn_clf import KNNClassifier
            from models.classification.catboost_clf import CatBoostClassifier
            model_classes = {
                'xgboost': XGBoostClassifier,
                'knn': KNNClassifier,
                'catboost': CatBoostClassifier
            }
        else:
            from models.regression.xgboost_reg import XGBoostRegressor
            from models.regression.lstm_reg import LSTMRegressor
            from models.regression.linear_reg import LinearRegressor
            model_classes = {
                'xgboost': XGBoostRegressor,
                'lstm': LSTMRegressor,
                'linear': LinearRegressor
            }

        model_class = model_classes.get(meta['model_name'].split('_')[0])
        if not model_class:
            # Try to match by name
            for key, cls in model_classes.items():
                if key in meta['model_name']:
                    model_class = cls
                    break

        if not model_class:
            raise ValueError(f"Could not determine model class for {meta['model_name']}")

        return load_model_with_metadata(model_class, model_dir, model_path.name)

    def predict_classification(self, features: dict) -> dict:
        """
        Predict signal (HOLD/BUY/SELL) with calibrated probabilities.

        Args:
            features: Dict with feature names and values

        Returns:
            Dict with prediction, probabilities, confidence
        """
        # Convert to DataFrame
        X = pd.DataFrame([features])

        # Prepare features
        X_prep, _ = self.cls_feature_engineer.prepare(X)

        # Predict
        probas = self.cls_calibrator.predict_proba(X_prep)
        pred_class = np.argmax(probas, axis=1)[0]

        class_names = ['HOLD', 'BUY', 'SELL']
        pred_label = class_names[pred_class]

        # Confidence = max probability
        confidence = float(np.max(probas))

        # Check if confident enough (optional threshold)
        confidence_threshold = 0.6
        is_confident = confidence >= confidence_threshold

        return {
            'prediction': pred_label,
            'prediction_class': int(pred_class),
            'probabilities': {
                'HOLD': float(probas[0, 0]),
                'BUY': float(probas[0, 1]),
                'SELL': float(probas[0, 2])
            },
            'confidence': confidence,
            'is_confident': is_confident,
            'confidence_threshold': confidence_threshold
        }

    def predict_regression(self, features: dict) -> dict:
        """
        Predict target price with prediction interval.

        Args:
            features: Dict with feature names and values

        Returns:
            Dict with prediction, interval, confidence
        """
        # Convert to DataFrame
        X = pd.DataFrame([features])

        # Prepare features
        X_prep, _ = self.reg_feature_engineer.prepare(X)

        # Predict
        pred_price = self.reg_model.predict(X_prep)[0]
        lower, upper = self.reg_intervals.predict_interval(self.reg_model, X_prep)
        lower, upper = float(lower[0]), float(upper[0])

        # Interval width as uncertainty measure
        interval_width = upper - lower
        relative_width = interval_width / abs(pred_price) if pred_price != 0 else float('inf')

        return {
            'predicted_price': float(pred_price),
            'prediction_interval': {
                'lower': lower,
                'upper': upper,
                'confidence_level': 0.95
            },
            'interval_width': interval_width,
            'relative_width': relative_width
        }

    def predict_batch(self, features_list: list) -> dict:
        """Predict for multiple samples."""
        cls_results = [self.predict_classification(f) for f in features_list]
        reg_results = [self.predict_regression(f) for f in features_list]

        return {
            'classification': cls_results,
            'regression': reg_results
        }


def main():
    parser = argparse.ArgumentParser(description='Make predictions using trained models')
    parser.add_argument('--cls-model', default='models/classification', help='Classification model directory')
    parser.add_argument('--reg-model', default='models/regression', help='Regression model directory')
    parser.add_argument('--config', default='config/settings.yaml', help='Config file path')
    parser.add_argument('--input', help='Input JSON file with features')
    parser.add_argument('--output', help='Output JSON file for predictions')

    args = parser.parse_args()

    predictor = StockPredictor(args.cls_model, args.reg_model, args.config)

    if args.input:
        with open(args.input) as f:
            features = json.load(f)

        if isinstance(features, list):
            results = predictor.predict_batch(features)
        else:
            cls_result = predictor.predict_classification(features)
            reg_result = predictor.predict_regression(features)
            results = {'classification': cls_result, 'regression': reg_result}

        print(json.dumps(results, indent=2))

        if args.output:
            with open(args.output, 'w') as f:
                json.dump(results, f, indent=2)
    else:
        # Interactive mode
        print("Enter features as JSON (or 'quit' to exit):")
        while True:
            try:
                line = input("> ")
                if line.strip().lower() == 'quit':
                    break
                features = json.loads(line)
                cls_result = predictor.predict_classification(features)
                reg_result = predictor.predict_regression(features)
                print(json.dumps({'classification': cls_result, 'regression': reg_result}, indent=2))
            except Exception as e:
                print(f"Error: {e}")


if __name__ == "__main__":
    main()