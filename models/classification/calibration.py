"""
Probability Calibration for Classification Models
Implements isotonic/sigmoid calibration with reliability diagrams.
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, Tuple, Optional
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import brier_score_loss
from sklearn.isotonic import IsotonicRegression
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import joblib
import logging
from pathlib import Path

from models.base import BaseClassifier

logger = logging.getLogger(__name__)


class _EstimatorWrapper(BaseEstimator, ClassifierMixin):
    """
    Sklearn-compatible wrapper for custom classifiers.

    Properly implements get_params/set_params for sklearn's clone() to work.
    """

    def __init__(self, base_estimator=None):
        self.base_estimator = base_estimator
        # Copy classes_ from base estimator if available
        if base_estimator is not None and hasattr(base_estimator, 'classes_'):
            self.classes_ = base_estimator.classes_

    def fit(self, X, y):
        # Already fitted, just return self
        return self

    def predict_proba(self, X):
        return self.base_estimator.predict_proba(X)

    def predict(self, X):
        return self.base_estimator.predict(X)

    def get_params(self, deep: bool = True):
        """Get parameters for sklearn clone."""
        params = {'base_estimator': self.base_estimator}
        if self.base_estimator and deep:
            # Also include base_estimator's params
            base_params = self.base_estimator.get_params(deep=deep)
            params.update(base_params)
        return params

    def set_params(self, **params):
        """Set parameters for sklearn clone."""
        base_estimator = params.pop('base_estimator', None)
        if base_estimator is not None:
            self.base_estimator = base_estimator
            if hasattr(base_estimator, 'classes_'):
                self.classes_ = base_estimator.classes_
        if self.base_estimator and params:
            self.base_estimator.set_params(**params)
        return self

    def __sklearn_tags__(self):
        """Tags for sklearn compatibility (newer API)."""
        from sklearn.utils._tags import Tags, ClassifierTags, TargetTags
        return Tags(
            estimator_type="classifier",
            target_tags=TargetTags(required=True),
            classifier_tags=ClassifierTags(),
            requires_fit=False,  # Already fitted
        )


class ProbabilityCalibrator:
    """Calibrate classifier probabilities."""

    def __init__(self, method: str = 'isotonic', cv: str = 'prefit', ensemble: bool = True):
        """
        Initialize calibrator.

        Args:
            method: 'isotonic' or 'sigmoid'
            cv: Cross-validation folds for calibration, or 'prefit' for already-fitted estimators
            ensemble: Whether to use ensemble of calibrators (only used when cv != 'prefit')
        """
        self.method = method
        self.cv = cv
        self.ensemble = ensemble
        self.calibrator = None
        self.is_fitted = False
        self.calibration_curves = {}

    def fit(self, estimator: BaseClassifier, X: pd.DataFrame, y: pd.Series) -> 'ProbabilityCalibrator':
        """Fit calibrator on validation data."""
        if not hasattr(estimator, 'predict_proba'):
            raise ValueError("Estimator must have predict_proba method")

        wrapper = _EstimatorWrapper(estimator)
        wrapper.classes_ = estimator.classes_

        self.calibrator = CalibratedClassifierCV(
            wrapper,
            method=self.method,
            cv=self.cv,
            ensemble=self.ensemble
        )

        # Fit on validation data (with prefit, estimator is not refitted)
        self.calibrator.fit(X, y)
        self.is_fitted = True

        logger.info(f"Calibrator fitted: method={self.method}, cv={self.cv}")
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Predict calibrated probabilities."""
        if not self.is_fitted:
            raise ValueError("Calibrator not fitted yet")

        return self.calibrator.predict_proba(X)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict class labels using calibrated probabilities."""
        proba = self.predict_proba(X)
        return np.argmax(proba, axis=1)

    def get_calibration_curve(self, X: pd.DataFrame, y: pd.Series,
                               n_bins: int = 10) -> Dict[str, Any]:
        """Compute calibration curve for each class."""
        if not self.is_fitted:
            raise ValueError("Calibrator not fitted yet")

        probas = self.predict_proba(X)
        n_classes = probas.shape[1]

        curves = {}
        for i in range(n_classes):
            prob_true, prob_pred = calibration_curve(
                (y == i).astype(int), probas[:, i], n_bins=n_bins, strategy='uniform'
            )
            curves[i] = {
                'prob_true': prob_true.tolist(),
                'prob_pred': prob_pred.tolist(),
                'class_name': getattr(self.calibrator, 'classes_', [f'class_{i}'])[i] if hasattr(self.calibrator, 'classes_') else f'class_{i}'
            }

        return curves

    def compute_brier_score(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, float]:
        """Compute Brier score for each class and overall."""
        if not self.is_fitted:
            raise ValueError("Calibrator not fitted yet")

        probas = self.predict_proba(X)
        n_classes = probas.shape[1]

        # Get class labels from calibrator
        if hasattr(self.calibrator, 'classes_') and self.calibrator.classes_ is not None:
            classes = self.calibrator.classes_
        else:
            classes = list(range(n_classes))

        scores = {}
        for i, cls in enumerate(classes):
            y_binary = (y == cls).astype(int)
            scores[f'class_{cls}'] = brier_score_loss(y_binary, probas[:, i])

        # Overall Brier score (multi-class)
        # Map string labels to integer indices
        class_to_idx = {cls: i for i, cls in enumerate(classes)}
        y_idx = np.array([class_to_idx.get(v, 0) for v in y])
        y_onehot = np.eye(n_classes)[y_idx]
        scores['overall'] = np.mean((probas - y_onehot) ** 2)

        return scores

    def save(self, path: Path) -> None:
        """Save calibrator."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        logger.info(f"Calibrator saved to {path}")

    @classmethod
    def load(cls, path: Path) -> 'ProbabilityCalibrator':
        """Load calibrator."""
        return joblib.load(path)


def calibrate_model(estimator: BaseClassifier, X_val: pd.DataFrame, y_val: pd.Series,
                    method: str = 'isotonic', cv: str = 'prefit') -> Tuple[BaseClassifier, ProbabilityCalibrator]:
    """
    Calibrate a trained model.

    Args:
        estimator: Already fitted classifier
        X_val: Validation features
        y_val: Validation targets
        method: 'isotonic' or 'sigmoid'
        cv: Cross-validation strategy. Use 'prefit' (default) for already-fitted estimators.

    Returns:
        (calibrated_estimator, calibrator)
    """
    # Create calibrator with prefit for already-trained models
    calibrator = ProbabilityCalibrator(method=method, cv=cv)
    calibrator.fit(estimator, X_val, y_val)

    # Create calibrated estimator wrapper
    class CalibratedEstimator(BaseClassifier):
        def __init__(self, base_estimator, calibrator):
            super().__init__(f"{base_estimator.name}_calibrated")
            self.base_estimator = base_estimator
            self.calibrator = calibrator
            self.classes_ = base_estimator.classes_
            self.feature_names = base_estimator.feature_names
            self.is_fitted = True

        def fit(self, X, y, **kwargs):
            # Already calibrated, just return self
            return self

        def predict_proba(self, X):
            return self.calibrator.predict_proba(X)

        def predict(self, X):
            # Map indices to class names
            pred_indices = self.calibrator.predict(X)
            return np.array([self.classes_[i] for i in pred_indices])

        def get_params(self):
            return self.base_estimator.get_params()

    calibrated = CalibratedEstimator(estimator, calibrator)

    # Evaluate calibration
    brier_before = {}
    probas_before = estimator.predict_proba(X_val)
    n_classes = probas_before.shape[1]
    for i in range(n_classes):
        y_binary = (y_val == i).astype(int)
        brier_before[f'class_{i}'] = brier_score_loss(y_binary, probas_before[:, i])

    brier_after = calibrator.compute_brier_score(X_val, y_val)

    logger.info(f"Brier score before calibration: {brier_before}")
    logger.info(f"Brier score after calibration: {brier_after}")

    return calibrated, calibrator


def plot_calibration_curves(calibrator: ProbabilityCalibrator,
                             X: pd.DataFrame, y: pd.Series,
                             output_path: Path,
                             n_bins: int = 10) -> None:
    """Plot reliability diagrams."""
    curves = calibrator.get_calibration_curve(X, y, n_bins)
    n_classes = len(curves)

    fig, axes = plt.subplots(1, n_classes, figsize=(5 * n_classes, 4))
    if n_classes == 1:
        axes = [axes]

    for i, ax in enumerate(axes):
        curve = curves[i]
        ax.plot([0, 1], [0, 1], 'k--', label='Perfect calibration')
        ax.plot(curve['prob_pred'], curve['prob_true'], 'o-', label=curve['class_name'])
        ax.set_xlabel('Mean Predicted Probability')
        ax.set_ylabel('Fraction of Positives')
        ax.set_title(f'Calibration Curve - {curve["class_name"]}')
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    logger.info(f"Calibration plot saved to {output_path}")


def evaluate_calibration(estimator: BaseClassifier, X: pd.DataFrame, y: pd.Series) -> Dict:
    """Comprehensive calibration evaluation."""
    from sklearn.metrics import log_loss

    probas = estimator.predict_proba(X)
    n_classes = probas.shape[1]

    # Overall metrics
    y_onehot = np.eye(n_classes)[y]
    brier_overall = np.mean((probas - y_onehot) ** 2)
    logloss = log_loss(y, probas)

    # Per-class metrics
    per_class = {}
    for i in range(n_classes):
        y_binary = (y == i).astype(int)
        brier = brier_score_loss(y_binary, probas[:, i])
        per_class[f'class_{i}'] = {'brier': brier}

    return {
        'brier_score_overall': brier_overall,
        'log_loss': logloss,
        'per_class': per_class
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    # Quick test
    from sklearn.datasets import make_classification
    from sklearn.model_selection import train_test_split
    from models.classification.xgboost_clf import XGBoostClassifier

    X, y = make_classification(n_samples=2000, n_features=20, n_classes=3, n_informative=10)
    X = pd.DataFrame(X, columns=[f'feat_{i}' for i in range(20)])
    y = pd.Series(y)

    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.3, random_state=42)

    clf = XGBoostClassifier()
    clf.fit(X_train, y_train, X_val, y_val)

    # Calibrate
    calibrated, calibrator = calibrate_model(clf, X_val, y_val)

    # Evaluate
    eval_results = evaluate_calibration(calibrated, X_val, y_val)
    print(f"Calibration evaluation: {eval_results}")