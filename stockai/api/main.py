"""FastAPI application for local stockAI predictions."""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware

from stockai.api.schemas import (
    ClassificationRequest,
    ClassificationResponse,
    HealthResponse,
    RegressionRequest,
    RegressionResponse,
)
from stockai.api.service import PredictionService
from stockai.config import get_settings

logger = logging.getLogger(__name__)

prediction_service: PredictionService | None = None
startup_error: str | None = None
started_at = time.monotonic()


def load_prediction_service() -> PredictionService:
    """Build the service from configured model artifacts."""
    return PredictionService()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load trained artifacts once and keep health available on load errors."""
    global prediction_service, startup_error, started_at
    started_at = time.monotonic()
    try:
        prediction_service = load_prediction_service()
        startup_error = None
        logger.info("Classification and regression artifacts loaded")
    except Exception as exc:
        prediction_service = None
        startup_error = str(exc)
        logger.exception("Prediction service could not load its artifacts")
    yield
    prediction_service = None


app = FastAPI(
    title="stockAI API",
    description="TCS stock signal and next-day price predictions",
    version="1.0.0",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=get_settings().api.cors_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization"],
)
WEB_ROOT = Path(__file__).resolve().parents[1] / "web"
app.mount("/assets", StaticFiles(directory=WEB_ROOT / "assets"), name="assets")


def _get_service() -> PredictionService:
    if prediction_service is None:
        detail = "Prediction models are unavailable"
        if startup_error:
            detail = f"{detail}: {startup_error}"
        raise HTTPException(status_code=503, detail=detail)
    return prediction_service


def _prediction_error(exc: ValueError) -> HTTPException:
    return HTTPException(status_code=422, detail=str(exc))


@app.get("/", tags=["service"])
async def frontend() -> FileResponse:
    """Serve the browser dashboard at the local API origin."""
    return FileResponse(WEB_ROOT / "index.html")


@app.get("/api", tags=["service"])
async def api_info() -> dict[str, Any]:
    return {
        "name": "stockAI API",
        "version": app.version,
        "status": "ready" if prediction_service else "degraded",
        "endpoints": {
            "health": "/health",
            "model_info": "/model/info",
            "features": "/features",
            "classification": "/predict/classification",
            "regression": "/predict/regression",
            "openapi": "/docs",
        },
    }


@app.get("/health", response_model=HealthResponse, tags=["service"])
async def health_check() -> HealthResponse:
    settings = get_settings()
    ready = prediction_service is not None
    drift_status: dict[str, Any] = {
        "enabled": settings.api.enable_drift_detection,
        "method": "maximum absolute training-set z-score",
        "threshold": settings.api.drift_zscore_threshold,
    }
    if prediction_service is not None:
        drift_status["reference_samples"] = len(prediction_service.reference_features)
        drift_status["regression_calibration_samples"] = len(
            prediction_service.regression_calibration_scores
        )
    if startup_error:
        drift_status["startup_error"] = startup_error
    return HealthResponse(
        status="healthy" if ready else "degraded",
        version=app.version,
        models_loaded={
            "classification": ready,
            "regression": ready,
        },
        drift_status=drift_status,
        uptime_seconds=max(0.0, time.monotonic() - started_at),
    )


@app.get("/features", tags=["models"])
async def get_features() -> dict[str, list[str]]:
    service = _get_service()
    return {
        "classification": service.classification_features,
        "regression": service.regression_features,
    }


@app.get("/features/classification", tags=["models"])
async def get_classification_features() -> list[str]:
    return _get_service().classification_features


@app.get("/features/regression", tags=["models"])
async def get_regression_features() -> list[str]:
    return _get_service().regression_features


@app.get("/features/sample", tags=["models"])
async def get_training_sample() -> dict[str, Any]:
    service = _get_service()
    return {
        "date": service.sample_date,
        "classification": {
            name: service.sample_features[name]
            for name in service.classification_features
        },
        "regression": {
            name: service.sample_features[name]
            for name in service.regression_features
        },
    }


@app.get("/model/info", tags=["models"])
async def model_info() -> dict[str, Any]:
    return _get_service().model_info()


@app.post(
    "/predict/classification",
    response_model=ClassificationResponse,
    tags=["predictions"],
)
async def predict_classification(request: ClassificationRequest) -> ClassificationResponse:
    service = _get_service()
    try:
        result = service.predict_classification(
            request.features,
            return_probabilities=request.return_probabilities,
            confidence_threshold=request.confidence_threshold,
        )
    except ValueError as exc:
        raise _prediction_error(exc) from exc
    return ClassificationResponse(**result)


@app.post(
    "/predict/regression",
    response_model=RegressionResponse,
    tags=["predictions"],
)
async def predict_regression(request: RegressionRequest) -> RegressionResponse:
    service = _get_service()
    try:
        result = service.predict_regression(
            request.features,
            return_interval=request.return_interval,
            confidence_level=request.confidence_level,
        )
    except ValueError as exc:
        raise _prediction_error(exc) from exc
    return RegressionResponse(**result)


if __name__ == "__main__":
    import uvicorn

    settings = get_settings()
    uvicorn.run(app, host=settings.api.host, port=settings.api.port)
