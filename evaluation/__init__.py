"""
Evaluation Module
Metrics and analysis for classification and regression models.
"""

from evaluation.classification_metrics import (
    evaluate_classification,
    compare_models as compare_classification_models,
    print_evaluation_report as print_classification_report,
)
from evaluation.regression_metrics import (
    evaluate_regression,
    compare_models as compare_regression_models,
    print_evaluation_report as print_regression_report,
)
from evaluation.shap_analysis import SHAPAnalyzer, run_shap_analysis

__all__ = [
    # Classification metrics
    "evaluate_classification",
    "compare_classification_models",
    "print_classification_report",
    # Regression metrics
    "evaluate_regression",
    "compare_regression_models",
    "print_regression_report",
    # SHAP
    "SHAPAnalyzer",
    "run_shap_analysis",
]

__version__ = "1.0.0"