"""
Health Check and Drift Detection API
Monitoring endpoints for model health.
"""

import logging
import json
from typing import Dict, List, Optional
from fastapi import APIRouter, HTTPException, Depends, Query
from scipy import stats
import numpy as np
import pandas as pd

from api.schemas import HealthResponse, DriftResponse, ErrorResponse
from pipeline.predict import StockPredictor

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/health", tags=["health"])

# Global predictor instance
_predictor: StockPredictor = None


def get_predictor() -> StockPredictor:
    """Dependency to get predictor instance."""
    global _predictor
    if _predictor is None:
        raise HTTPException(status_code=503, detail="Predictor not initialized")
    return _predictor


def init_predictor(cls_model_dir: str, reg_model_dir: str, config_path: str):
    """Initialize global predictor."""
    global _predictor
    _predictor = StockPredictor(cls_model_dir, reg_model_dir, config_path)


# Reference distributions for drift detection (populated at startup)
_reference_stats: Dict[str, Dict] = {}


def compute_population_stability_index(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """
    Compute Population Stability Index (PSI) between two distributions.

    PSI < 0.1: No significant drift
    0.1 <= PSI < 0.2: Moderate drift
    PSI >= 0.2: Significant drift
    """
    # Create bins based on expected distribution
    try:
        _, bin_edges = np.histogram(expected, bins=bins)
        # Ensure bin edges cover actual range
        bin_edges[0] = -np.inf
        bin_edges[-1] = np.inf

        expected_hist, _ = np.histogram(expected, bins=bin_edges)
        actual_hist, _ = np.histogram(actual, bins=bin_edges)

        # Avoid division by zero
        expected_perc = expected_hist / len(expected)
        actual_perc = actual_hist / len(actual)

        # Add small epsilon
        eps = 1e-10
        expected_perc = expected_perc + eps
        actual_perc = actual_perc + eps

        psi = np.sum((actual_perc - expected_perc) * np.log(actual_perc / expected_perc))
        return float(psi)
    except Exception:
        return 0.0


def initialize_drift_detection(predictor: StockPredictor, reference_data: pd.DataFrame):
    """Initialize reference statistics from training data."""
    global _reference_stats

    # Prepare features
    X_cls, _ = predictor.cls_feature_engineer.prepare(reference_data.copy())
    X_reg, _ = predictor.reg_feature_engineer.prepare(reference_data.copy())

    # Store reference statistics for each feature
    for feat in X_cls.columns:
        _reference_stats[f"cls_{feat}"] = {
            'mean': float(X_cls[feat].mean()),
            'std': float(X_cls[feat].std()),
            'min': float(X_cls[feat].min()),
            'max': float(X_cls[feat].max()),
            'values': X_cls[feat].values  # For PSI
        }

    for feat in X_reg.columns:
        if f"reg_{feat}" not in _reference_stats:
            _reference_stats[f"reg_{feat}"] = {
                'mean': float(X_reg[feat].mean()),
                'std': float(X_reg[feat].std()),
                'min': float(X_reg[feat].min()),
                'max': float(X_reg[feat].max()),
                'values': X_reg[feat].values
            }

    logger.info(f"Drift detection initialized with {len(_reference_stats)} features")


@router.get("", response_model=HealthResponse,
            responses={503: {"model": ErrorResponse}})
async def health_check(
    predictor: StockPredictor = Depends(get_predictor)
):
    """
    Health check endpoint.

    Returns model loading status and drift detection status.
    """
    return HealthResponse(
        status="healthy",
        version="1.0.0",
        models_loaded={
            "classification": predictor.cls_model is not None,
            "regression": predictor.reg_model is not None,
            "calibrator": predictor.cls_calibrator is not None,
            "intervals": predictor.reg_intervals is not None
        },
        drift_detected=None  # Will be populated if drift check is run
    )


@router.get("/drift", response_model=DriftResponse,
            responses={400: {"model": ErrorResponse}, 503: {"model": ErrorResponse}})
async def check_drift(
    features: str = Query(..., description="JSON object of feature names and values"),
    threshold: float = Query(0.2, ge=0.05, le=0.5, description="PSI threshold for drift detection"),
    predictor: StockPredictor = Depends(get_predictor)
):
    """
    Check for feature drift using Population Stability Index.

    Compares input feature distributions against training reference distributions.
    """
    try:
        features = json.loads(features)
    except (TypeError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=400, detail="features must be a JSON object") from exc
    if not isinstance(features, dict) or not all(isinstance(v, (int, float)) for v in features.values()):
        raise HTTPException(status_code=400, detail="features must map names to numeric values")

    if not _reference_stats:
        raise HTTPException(status_code=503, detail="Drift detection not initialized")

    psi_values = {}
    features_above_threshold = []

    for feat, value in features.items():
        # Check both classification and regression feature names
        ref_key = None
        for key in _reference_stats:
            if key.endswith(feat) or feat.endswith(key.replace('cls_', '').replace('reg_', '')):
                ref_key = key
                break

        if ref_key and ref_key in _reference_stats:
            ref_values = _reference_stats[ref_key]['values']
            # For single value, create small array
            actual = np.array([value])
            psi = compute_population_stability_index(ref_values, actual)
            psi_values[feat] = psi

            if psi >= threshold:
                features_above_threshold.append(feat)
        else:
            psi_values[feat] = None

    drift_detected = len(features_above_threshold) > 0

    return DriftResponse(
        drift_detected=drift_detected,
        psi_values={k: v for k, v in psi_values.items() if v is not None},
        threshold=threshold,
        features_above_threshold=features_above_threshold
    )


@router.get("/drift/batch", response_model=DriftResponse,
            responses={400: {"model": ErrorResponse}, 503: {"model": ErrorResponse}})
async def check_drift_batch(
    samples: List[Dict[str, float]],
    threshold: float = Query(0.2, ge=0.05, le=0.5),
    predictor: StockPredictor = Depends(get_predictor)
):
    """
    Check for feature drift on batch of samples.

    Aggregates PSI across all samples.
    """
    if not _reference_stats:
        raise HTTPException(status_code=503, detail="Drift detection not initialized")

    if not samples:
        raise HTTPException(status_code=400, detail="No samples provided")

    # Aggregate all samples per feature
    feature_values = {}
    for sample in samples:
        for feat, value in sample.items():
            if feat not in feature_values:
                feature_values[feat] = []
            feature_values[feat].append(value)

    psi_values = {}
    features_above_threshold = []

    for feat, values in feature_values.items():
        ref_key = None
        for key in _reference_stats:
            if key.endswith(feat) or feat.endswith(key.replace('cls_', '').replace('reg_', '')):
                ref_key = key
                break

        if ref_key and ref_key in _reference_stats:
            ref_values = _reference_stats[ref_key]['values']
            actual = np.array(values)
            psi = compute_population_stability_index(ref_values, actual)
            psi_values[feat] = psi

            if psi >= threshold:
                features_above_threshold.append(feat)
        else:
            psi_values[feat] = None

    drift_detected = len(features_above_threshold) > 0

    return DriftResponse(
        drift_detected=drift_detected,
        psi_values={k: v for k, v in psi_values.items() if v is not None},
        threshold=threshold,
        features_above_threshold=features_above_threshold
    )


@router.get("/model/status")
async def model_status(
    predictor: StockPredictor = Depends(get_predictor)
):
    """Get detailed model status."""
    cls_meta = predictor.cls_meta
    reg_meta = predictor.reg_meta

    return {
        "classification": {
            "model_name": cls_meta.model_name,
            "task_type": cls_meta.task_type,
            "training_date": cls_meta.training_date.isoformat() if cls_meta.training_date else None,
            "feature_count": len(cls_meta.feature_names),
            "features": cls_meta.feature_names[:10],  # First 10
            "metrics": cls_meta.metrics
        },
        "regression": {
            "model_name": reg_meta.model_name,
            "task_type": reg_meta.task_type,
            "training_date": reg_meta.training_date.isoformat() if reg_meta.training_date else None,
            "feature_count": len(reg_meta.feature_names),
            "features": reg_meta.feature_names[:10],
            "metrics": reg_meta.metrics
        },
        "drift_detection": {
            "initialized": len(_reference_stats) > 0,
            "features_monitored": len(_reference_stats)
        }
    }
