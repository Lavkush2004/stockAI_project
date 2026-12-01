"""
Main FastAPI Application
"""

from fastapi import FastAPI, Depends
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
import logging
import yaml
from pathlib import Path

from api.classification_api import router as classification_router, init_predictor as init_cls_predictor
from api.regression_api import router as regression_router, init_predictor as init_reg_predictor
from api.health import router as health_router, init_predictor as init_health_predictor, initialize_drift_detection
from pipeline.predict import StockPredictor
from data.loader import load_and_validate

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Global predictor
_predictor: StockPredictor = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan handler."""
    global _predictor

    # Load config
    config_path = "config/settings.yaml"
    with open(config_path) as f:
        config = yaml.safe_load(f)

    # Initialize predictor
    cls_model_dir = config.get('api', {}).get('cls_model_dir', 'models/classification')
    reg_model_dir = config.get('api', {}).get('reg_model_dir', 'models/regression')

    _predictor = StockPredictor(cls_model_dir, reg_model_dir, config_path)

    # Initialize API modules
    init_cls_predictor(cls_model_dir, reg_model_dir, config_path)
    init_reg_predictor(cls_model_dir, reg_model_dir, config_path)
    init_health_predictor(cls_model_dir, reg_model_dir, config_path)

    # Initialize drift detection with training data
    try:
        df, _ = load_and_validate(config_path)
        initialize_drift_detection(_predictor, df)
    except Exception as e:
        logger.warning(f"Could not initialize drift detection: {e}")

    logger.info("Application startup complete")
    yield

    # Shutdown
    logger.info("Application shutting down")


app = FastAPI(
    title="stockAI API",
    description="Stock prediction API for TCS (Classification + Regression)",
    version="1.0.0",
    lifespan=lifespan
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
app.include_router(classification_router)
app.include_router(regression_router)
app.include_router(health_router)


@app.get("/")
async def root():
    return {
        "name": "stockAI API",
        "version": "1.0.0",
        "description": "Stock prediction for TCS - Classification (HOLD/BUY/SELL) + Regression (Target Price)",
        "endpoints": {
            "classification": "/classification/predict",
            "regression": "/regression/predict",
            "health": "/health",
            "drift": "/health/drift"
        }
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)