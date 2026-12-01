#!/usr/bin/env python
"""Serve API for stockAI."""

import sys
import logging
from pathlib import Path

project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

import uvicorn
from stockai.config import load_settings

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def main():
    """Start API server."""
    settings = load_settings()

    logger.info(f"Starting API server on {settings.api.host}:{settings.api.port}")
    logger.info("Prediction endpoints: /predict/classification and /predict/regression")
    logger.info("Interactive API docs: /docs")

    uvicorn.run(
        "stockai.api.main:app",
        host=settings.api.host,
        port=settings.api.port,
        reload=True,
    )


if __name__ == "__main__":
    main()
