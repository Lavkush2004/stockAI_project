"""Load trained stockAI artifacts and serve single-row predictions."""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from stockai.config import Settings, get_settings

logger = logging.getLogger(__name__)


class PredictionService:
    """Runtime adapter for the trained model artifacts in the project."""

    CLASS_NAMES = ("HOLD", "BUY", "SELL")

    def __init__(self, settings: Settings | None = None, project_root: Path | None = None):
        self.settings = settings or get_settings()
        self.project_root = project_root or Path(__file__).resolve().parents[2]
        api = self.settings.api

        self.classification_bundle = self._load_bundle(api.classification_model_path)
        self.classification_model = self.classification_bundle.get("model")
        self.classification_metadata = self._load_json(api.classification_metadata_path)
        self.classification_features = self._feature_names(
            self.classification_bundle, self.classification_metadata, "classification"
        )
        self.classification_calibrator = joblib.load(
            self._path(api.classification_calibrator_path)
        )
        self._normalize_calibrator(self.classification_calibrator)
        self.classification_calibrated = False

        self.regression_bundle = self._load_bundle(api.regression_model_path)
        self.regression_model = self.regression_bundle.get("model")
        self.regression_metadata = self._load_json(api.regression_metadata_path)
        self.regression_features = self._feature_names(
            self.regression_bundle, self.regression_metadata, "regression"
        )
        self.regression_summary = self._load_json(api.regression_training_summary_path)

        if self.classification_model is None:
            raise ValueError("Classification model artifact does not contain a fitted model")
        if self.classification_calibrator is None:
            raise ValueError("Classification calibrator artifact is empty")
        if self.regression_model is None:
            raise ValueError("Regression model artifact does not contain a fitted model")

        self._load_reference_data()

    def _path(self, value: str) -> Path:
        path = Path(value).expanduser()
        return path if path.is_absolute() else self.project_root / path

    def _load_bundle(self, path: str) -> dict[str, Any]:
        resolved = self._path(path)
        if not resolved.is_file():
            raise FileNotFoundError(f"Model artifact not found: {resolved}")
        artifact = joblib.load(resolved)
        if not isinstance(artifact, dict):
            raise ValueError(f"Expected a model bundle at {resolved}")
        return artifact

    def _load_json(self, path: str) -> dict[str, Any]:
        resolved = self._path(path)
        if not resolved.is_file():
            raise FileNotFoundError(f"Model metadata not found: {resolved}")
        with resolved.open(encoding="utf-8") as handle:
            return json.load(handle)

    @staticmethod
    def _feature_names(bundle: dict[str, Any], metadata: dict[str, Any], task: str) -> list[str]:
        names = metadata.get("feature_names") or bundle.get("feature_names")
        if not names or not all(isinstance(name, str) for name in names):
            raise ValueError(f"No valid {task} feature list found in model artifacts")
        return list(names)

    @staticmethod
    def _normalize_calibrator(calibrator: Any) -> None:
        """Normalize sklearn 1.6 pickle attributes for newer sklearn releases."""
        fitted_calibrator = getattr(calibrator, "calibrator", None)
        if fitted_calibrator is None:
            raise ValueError("Classification calibrator has no fitted sklearn calibrator")

        if hasattr(fitted_calibrator, "classes_"):
            fitted_calibrator.classes_ = np.asarray(fitted_calibrator.classes_)
        for calibrated in getattr(fitted_calibrator, "calibrated_classifiers_", []):
            if hasattr(calibrated, "classes"):
                calibrated.classes = np.asarray(calibrated.classes)
            estimator = getattr(calibrated, "estimator", None)
            if estimator is not None and hasattr(estimator, "classes_"):
                estimator.classes_ = np.asarray(estimator.classes_)

    def _load_reference_data(self) -> None:
        data_path = self._path(self.settings.data.path)
        if not data_path.is_file():
            raise FileNotFoundError(f"Reference dataset not found: {data_path}")

        frame = pd.read_csv(data_path)
        date_col = self.settings.data.date_column
        if date_col not in frame:
            raise ValueError(f"Reference dataset is missing date column {date_col!r}")
        frame[date_col] = pd.to_datetime(frame[date_col], errors="raise")
        frame = frame.sort_values(date_col).reset_index(drop=True)

        split_info = self.regression_summary.get("split_info", {})
        train_range = split_info.get("train_date_range")
        validation_range = split_info.get("val_date_range")
        if not train_range or not validation_range:
            raise ValueError("Regression training summary must contain train and validation date ranges")

        train_start, train_end = map(pd.Timestamp, train_range)
        validation_start, validation_end = map(pd.Timestamp, validation_range)
        train_rows = frame.loc[frame[date_col].between(train_start, train_end)]
        validation_rows = frame.loc[frame[date_col].between(validation_start, validation_end)]
        missing = [name for name in self.regression_features if name not in frame]
        if missing:
            raise ValueError(f"Reference dataset is missing regression features: {missing}")
        if not len(train_rows) or not len(validation_rows):
            raise ValueError("Training summary date ranges do not match the reference dataset")

        class_validation = validation_rows[self.classification_features]
        try:
            calibrated_validation = np.asarray(
                self.classification_calibrator.predict_proba(class_validation), dtype=float
            )
            # The checked-in calibrator currently collapses every prediction
            # to uniform probabilities. Avoid presenting those as confidence.
            self.classification_calibrated = bool(
                calibrated_validation.ndim == 2
                and calibrated_validation.shape[1] == len(self.CLASS_NAMES)
                and np.isfinite(calibrated_validation).all()
                and np.ptp(calibrated_validation, axis=0).max() > 1e-8
            )
        except Exception:
            logger.warning("Saved classifier calibrator is incompatible; using base model probabilities")
            self.classification_calibrated = False
        if not self.classification_calibrated:
            logger.warning(
                "Saved classifier calibrator is degenerate; serving base model probabilities"
            )

        self.reference_features = frame.loc[train_rows.index, self.regression_features]
        latest_training_row = train_rows.iloc[-1]
        self.sample_date = latest_training_row[date_col].date().isoformat()
        all_model_features = list(dict.fromkeys(
            self.classification_features + self.regression_features
        ))
        self.sample_features = {
            name: float(latest_training_row[name])
            for name in all_model_features
            if name in latest_training_row and pd.notna(latest_training_row[name])
        }
        target_name = self.settings.data.target_price_column
        if target_name not in validation_rows:
            raise ValueError(f"Reference dataset is missing regression target {target_name!r}")

        validation_X = validation_rows[self.regression_features]
        validation_y = validation_rows[target_name].to_numpy(dtype=float)
        validation_predictions = self._predict_regression_matrix(validation_X)
        residuals = np.abs(validation_y - validation_predictions)
        residuals = residuals[np.isfinite(residuals)]
        if not len(residuals):
            raise ValueError("Could not calculate regression calibration residuals")
        self.regression_calibration_scores = np.sort(residuals)

    def _ordered_row(self, features: dict[str, float], expected: list[str], task: str) -> pd.DataFrame:
        missing = [name for name in expected if name not in features]
        if missing:
            raise ValueError(f"Missing required {task} features: {missing}")
        values = [features[name] for name in expected]
        if not all(math.isfinite(float(value)) for value in values):
            raise ValueError("Feature values must all be finite numbers")
        return pd.DataFrame([dict(zip(expected, values))], columns=expected)

    def _drift_score(self, row: pd.DataFrame) -> tuple[float, bool]:
        means = self.reference_features.mean()
        standard_deviations = self.reference_features.std(ddof=0).replace(0, np.nan)
        scores = ((row.iloc[0] - means).abs() / standard_deviations).replace(
            [np.inf, -np.inf], np.nan
        ).dropna()
        score = float(scores.max()) if len(scores) else 0.0
        threshold = self.settings.api.drift_zscore_threshold
        return score, score >= threshold

    def predict_classification(
        self,
        features: dict[str, float],
        return_probabilities: bool = True,
        confidence_threshold: float | None = None,
    ) -> dict[str, Any]:
        row = self._ordered_row(features, self.classification_features, "classification")
        try:
            if not self.classification_calibrated:
                raise RuntimeError("Saved calibrator is degenerate")
            probabilities = np.asarray(self.classification_calibrator.predict_proba(row), dtype=float)
        except Exception:
            logger.warning("Using base classifier probabilities because calibration is unavailable")
            probabilities = np.asarray(self.classification_model.predict_proba(row), dtype=float)
        if probabilities.shape != (1, len(self.CLASS_NAMES)) or not np.isfinite(probabilities).all():
            raise RuntimeError("Classification model returned invalid probabilities")
        row_sums = probabilities.sum(axis=1, keepdims=True)
        if np.any(row_sums <= 0):
            raise RuntimeError("Classification model returned zero probability mass")
        probabilities = probabilities / row_sums

        predicted_index = int(np.argmax(probabilities[0]))
        confidence = float(probabilities[0, predicted_index])
        threshold = (
            confidence_threshold
            if confidence_threshold is not None
            else self.settings.api.classification_confidence_threshold
        )
        drift_score, drift_detected = self._drift_score(row)
        return {
            "predicted_class": self.CLASS_NAMES[predicted_index],
            "probabilities": (
                {name: float(value) for name, value in zip(self.CLASS_NAMES, probabilities[0])}
                if return_probabilities else None
            ),
            "confidence": confidence,
            "confidence_flag": confidence >= threshold,
            "model_version": self.classification_metadata.get("model_name", "classification"),
            "probabilities_calibrated": self.classification_calibrated,
            "drift_detected": drift_detected,
            "drift_score": drift_score,
        }

    def _predict_regression_matrix(self, features: pd.DataFrame) -> np.ndarray:
        matrix = xgb.DMatrix(features, feature_names=self.regression_features)
        best_iteration = getattr(self.regression_model, "best_iteration", None)
        if best_iteration is None:
            return np.asarray(self.regression_model.predict(matrix), dtype=float)
        return np.asarray(
            self.regression_model.predict(matrix, iteration_range=(0, int(best_iteration) + 1)),
            dtype=float,
        )

    def predict_regression(
        self,
        features: dict[str, float],
        return_interval: bool = True,
        confidence_level: float = 0.95,
    ) -> dict[str, Any]:
        row = self._ordered_row(features, self.regression_features, "regression")
        prediction = float(self._predict_regression_matrix(row)[0])
        drift_score, drift_detected = self._drift_score(row)

        interval = None
        interval_reliable = True
        if return_interval:
            scores = self.regression_calibration_scores
            rank = min(int(math.ceil((len(scores) + 1) * confidence_level)), len(scores))
            radius = float(scores[rank - 1])
            lower, upper = prediction - radius, prediction + radius
            interval = {"lower": lower, "upper": upper}
            relative_width = (upper - lower) / max(abs(prediction), 1e-12)
            interval_reliable = relative_width <= self.settings.api.max_relative_interval_width

        return {
            "predicted_price": prediction,
            "prediction_interval": interval,
            "confidence_level": confidence_level if return_interval else None,
            "confidence_flag": interval_reliable and not drift_detected,
            "model_version": self.regression_metadata.get("model_name", "regression"),
            "drift_detected": drift_detected,
            "drift_score": drift_score,
        }

    def model_info(self) -> dict[str, Any]:
        return {
            "classification": {
                "model_type": type(self.classification_model).__name__,
                "model_version": self.classification_metadata.get("model_name", "classification"),
                "features": self.classification_features,
                "classes": list(self.CLASS_NAMES),
                "probabilities_calibrated": self.classification_calibrated,
                "metrics": self.classification_metadata.get("metrics", {}),
            },
            "regression": {
                "model_type": type(self.regression_model).__name__,
                "model_version": self.regression_metadata.get("model_name", "regression"),
                "features": self.regression_features,
                "metrics": self.regression_metadata.get("metrics", {}),
                "calibration_samples": len(self.regression_calibration_scores),
            },
        }
