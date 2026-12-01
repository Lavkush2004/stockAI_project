#!/usr/bin/env python
"""Evaluate trained models for stockAI."""

import sys
import logging
from pathlib import Path

project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

import pandas as pd
import numpy as np

from stockai.config import load_settings

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def evaluate_classification(model, X_test, y_test, class_names=None):
    """Evaluate classification model."""
    from sklearn.metrics import (
        classification_report, confusion_matrix, f1_score,
        precision_score, recall_score, accuracy_score
    )

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test) if hasattr(model, "predict_proba") else None

    if class_names is None:
        class_names = sorted(y_test.unique())

    # Overall metrics
    macro_f1 = f1_score(y_test, y_pred, average='macro')
    accuracy = accuracy_score(y_test, y_pred)

    # Per-class metrics
    precision = precision_score(y_test, y_pred, average=None, labels=class_names)
    recall = recall_score(y_test, y_pred, average=None, labels=class_names)
    f1 = f1_score(y_test, y_pred, average=None, labels=class_names)

    results = {
        'macro_f1': macro_f1,
        'accuracy': accuracy,
        'per_class': {
            cls: {'precision': p, 'recall': r, 'f1': f}
            for cls, p, r, f in zip(class_names, precision, recall, f1)
        },
        'confusion_matrix': confusion_matrix(y_test, y_pred, labels=class_names).tolist(),
        'classification_report': classification_report(y_test, y_pred, target_names=class_names),
    }

    return results


def evaluate_regression(model, X_test, y_test):
    """Evaluate regression model."""
    from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_absolute_percentage_error

    y_pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mape = mean_absolute_percentage_error(y_test, y_pred)

    # Directional accuracy
    actual_dir = np.sign(y_test.values - np.roll(y_test.values, 1))
    pred_dir = np.sign(y_pred - np.roll(y_test.values, 1))
    directional_acc = np.mean(actual_dir[1:] == pred_dir[1:])

    results = {
        'mae': mae,
        'rmse': rmse,
        'mape': mape,
        'directional_accuracy': directional_acc,
        'predictions': y_pred.tolist(),
        'actuals': y_test.tolist(),
    }

    return results


def main():
    """Main evaluation script."""
    settings = load_settings()

    logger.info("Evaluation script - model evaluation not yet implemented")
    logger.info("This will:")
    logger.info("  1. Load trained models from artifacts/")
    logger.info("  2. Load test splits")
    logger.info("  3. Run evaluate_classification() and evaluate_regression()")
    logger.info("  4. Generate comparison reports and plots")
    logger.info("  5. Run SHAP analysis for best classification model")
    logger.info("  6. Generate calibration curves and prediction intervals")


if __name__ == "__main__":
    main()