#!/usr/bin/env python3
"""
Main Training Script
Runs both classification and regression training pipelines.
"""

import sys
import argparse
import logging
import time
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from pipeline.train_classification import main as train_classification
from pipeline.train_regression import main as train_regression

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def main(config_path: str = "config/settings.yaml",
         cls_output: str = "models/classification",
         reg_output: str = "models/regression",
         run_shap: bool = True):
    """Run complete training for both models."""

    start_time = time.time()

    logger.info("=" * 60)
    logger.info("stockAI - Complete Training Pipeline")
    logger.info("=" * 60)

    # Train classification
    logger.info("\n" + "=" * 60)
    logger.info("PHASE 1: CLASSIFICATION TRAINING")
    logger.info("=" * 60)
    cls_start = time.time()
    cls_name, cls_model, cls_summary = train_classification(config_path, cls_output, run_shap)
    cls_time = time.time() - cls_start
    logger.info(f"Classification training completed in {cls_time:.1f}s")

    # Train regression
    logger.info("\n" + "=" * 60)
    logger.info("PHASE 2: REGRESSION TRAINING")
    logger.info("=" * 60)
    reg_start = time.time()
    reg_name, reg_model, reg_summary = train_regression(config_path, reg_output)
    reg_time = time.time() - reg_start
    logger.info(f"Regression training completed in {reg_time:.1f}s")

    # Combined summary
    total_time = time.time() - start_time
    combined_summary = {
        'total_training_time_seconds': total_time,
        'classification': {
            'model': cls_name,
            'training_time_seconds': cls_time,
            'summary': cls_summary
        },
        'regression': {
            'model': reg_name,
            'training_time_seconds': reg_time,
            'summary': reg_summary
        }
    }

    # Save combined summary
    import json
    combined_path = Path(cls_output).parent / 'training_summary_combined.json'
    with open(combined_path, 'w') as f:
        json.dump(combined_summary, f, indent=2, default=str)

    logger.info("\n" + "=" * 60)
    logger.info("TRAINING COMPLETE")
    logger.info("=" * 60)
    logger.info(f"Total time: {total_time:.1f}s")
    logger.info(f"Best classification model: {cls_name}")
    logger.info(f"Best regression model: {reg_name}")
    logger.info(f"Combined summary saved to: {combined_path}")

    return combined_summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train all stockAI models')
    parser.add_argument('--config', default='config/settings.yaml', help='Config file path')
    parser.add_argument('--cls-output', default='models/classification', help='Classification output directory')
    parser.add_argument('--reg-output', default='models/regression', help='Regression output directory')
    parser.add_argument('--no-shap', action='store_true', help='Skip SHAP analysis')

    args = parser.parse_args()

    main(args.config, args.cls_output, args.reg_output, not args.no_shap)