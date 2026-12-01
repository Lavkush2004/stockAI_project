"""
Classification Models
XGBoost, KNN, CatBoost classifiers with tuning and calibration.
"""

from models.classification.xgboost_clf import XGBoostClassifier, create_xgboost_classifier
from models.classification.knn_clf import KNNClassifier, create_knn_classifier
from models.classification.catboost_clf import CatBoostClassifier, create_catboost_classifier
from models.classification.tuning import (
    ClassificationTuner,
    tune_all_models,
    select_best_model,
    CLASSIFICATION_SCORERS,
)
from models.classification.calibration import (
    ProbabilityCalibrator,
    calibrate_model,
    evaluate_calibration,
    plot_calibration_curves,
)

__all__ = [
    # Models
    "XGBoostClassifier",
    "create_xgboost_classifier",
    "KNNClassifier",
    "create_knn_classifier",
    "CatBoostClassifier",
    "create_catboost_classifier",
    # Tuning
    "ClassificationTuner",
    "tune_all_models",
    "select_best_model",
    "CLASSIFICATION_SCORERS",
    # Calibration
    "ProbabilityCalibrator",
    "calibrate_model",
    "evaluate_calibration",
    "plot_calibration_curves",
]

__version__ = "1.0.0"