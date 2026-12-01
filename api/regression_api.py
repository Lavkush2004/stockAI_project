"""
Regression API Endpoints
FastAPI routes for regression predictions.
"""

import logging
from typing import Dict, List
from fastapi import APIRouter, HTTPException, Depends

from api.schemas import (
    RegressionFeatures, RegressionResponse,
    BatchRegressionRequest, BatchRegressionResponse,
    ErrorResponse
)
from pipeline.predict import StockPredictor

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/regression", tags=["regression"])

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
    logger.info("Predictor initialized")


@router.post("/predict", response_model=RegressionResponse,
             responses={400: {"model": ErrorResponse}, 503: {"model": ErrorResponse}})
async def predict_regression(
    features: RegressionFeatures,
    predictor: StockPredictor = Depends(get_predictor)
):
    """
    Predict target price with prediction interval.

    Returns the predicted price, 95% prediction interval, and uncertainty measures.
    """
    try:
        feature_dict = features.model_dump(by_alias=True)
        result = predictor.predict_regression(feature_dict)

        return RegressionResponse(**result)

    except ValueError as e:
        logger.error(f"Validation error: {e}")
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail="Internal prediction error")


@router.post("/predict/batch", response_model=BatchRegressionResponse,
             responses={400: {"model": ErrorResponse}, 503: {"model": ErrorResponse}})
async def predict_regression_batch(
    request: BatchRegressionRequest,
    predictor: StockPredictor = Depends(get_predictor)
):
    """
    Predict prices for multiple samples.

    Maximum 100 samples per request.
    """
    try:
        features_list = [f.model_dump(by_alias=True) for f in request.samples]
        results = predictor.predict_batch(features_list)

        reg_results = [
            RegressionResponse(**r) for r in results['regression']
        ]

        return BatchRegressionResponse(predictions=reg_results)

    except ValueError as e:
        logger.error(f"Validation error: {e}")
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Batch prediction error: {e}")
        raise HTTPException(status_code=500, detail="Internal prediction error")


@router.get("/features", response_model=List[str])
async def get_regression_features():
    """Get list of required regression features."""
    from features.classification import RegressionFeatureEngineer
    engineer = RegressionFeatureEngineer()
    return engineer.get_feature_names()


@router.get("/model/info")
async def get_model_info(
    predictor: StockPredictor = Depends(get_predictor)
):
    """Get regression model metadata."""
    meta = predictor.reg_meta
    return {
        "model_name": meta.model_name,
        "task_type": meta.task_type,
        "training_date": meta.training_date.isoformat() if meta.training_date else None,
        "feature_count": len(meta.feature_names),
        "metrics": meta.metrics
    }