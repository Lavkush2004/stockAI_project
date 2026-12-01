"""
Classification API Endpoints
FastAPI routes for classification predictions.
"""

import logging
from typing import Dict, List
from fastapi import APIRouter, HTTPException, Depends, BackgroundTasks
from fastapi.responses import JSONResponse

from api.schemas import (
    ClassificationFeatures, ClassificationResponse,
    BatchClassificationRequest, BatchClassificationResponse,
    ErrorResponse
)
from pipeline.predict import StockPredictor

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/classification", tags=["classification"])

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


@router.post("/predict", response_model=ClassificationResponse,
             responses={400: {"model": ErrorResponse}, 503: {"model": ErrorResponse}})
async def predict_classification(
    features: ClassificationFeatures,
    predictor: StockPredictor = Depends(get_predictor)
):
    """
    Predict stock signal (HOLD/BUY/SELL) with calibrated probabilities.

    Returns the predicted class, class probabilities, and confidence score.
    """
    try:
        feature_dict = features.model_dump()
        result = predictor.predict_classification(feature_dict)

        return ClassificationResponse(**result)

    except ValueError as e:
        logger.error(f"Validation error: {e}")
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail="Internal prediction error")


@router.post("/predict/batch", response_model=BatchClassificationResponse,
             responses={400: {"model": ErrorResponse}, 503: {"model": ErrorResponse}})
async def predict_classification_batch(
    request: BatchClassificationRequest,
    predictor: StockPredictor = Depends(get_predictor)
):
    """
    Predict signals for multiple samples.

    Maximum 100 samples per request.
    """
    try:
        features_list = [f.model_dump() for f in request.samples]
        results = predictor.predict_batch(features_list)

        cls_results = [
            ClassificationResponse(**r) for r in results['classification']
        ]

        return BatchClassificationResponse(predictions=cls_results)

    except ValueError as e:
        logger.error(f"Validation error: {e}")
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Batch prediction error: {e}")
        raise HTTPException(status_code=500, detail="Internal prediction error")


@router.get("/features", response_model=List[str])
async def get_classification_features():
    """Get list of required classification features."""
    from features.classification import ClassificationFeatureEngineer
    engineer = ClassificationFeatureEngineer()
    return engineer.get_feature_names()


@router.get("/model/info")
async def get_model_info(
    predictor: StockPredictor = Depends(get_predictor)
):
    """Get classification model metadata."""
    meta = predictor.cls_meta
    return {
        "model_name": meta.model_name,
        "task_type": meta.task_type,
        "training_date": meta.training_date.isoformat() if meta.training_date else None,
        "feature_count": len(meta.feature_names),
        "metrics": meta.metrics
    }