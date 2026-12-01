#!/usr/bin/env python3
"""
Serve Script
Starts the FastAPI server for stockAI.
"""

import sys
import argparse
import logging
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import uvicorn
from stockai.config import get_settings

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def main(
    host: str | None = None,
    port: int | None = None,
    reload: bool = False,
    workers: int = 1
):
    """Start the FastAPI server."""
    settings = get_settings()
    host = host or settings.api.host
    port = port or settings.api.port
    logger.info(f"Starting stockAI API on {host}:{port}")

    uvicorn.run(
        "stockai.api.main:app",
        host=host,
        port=port,
        reload=reload,
        workers=workers,
        log_level="info"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Start stockAI API server')
    parser.add_argument('--host', help='Host to bind (defaults to config)')
    parser.add_argument('--port', type=int, help='Port to bind (defaults to config)')
    parser.add_argument('--reload', action='store_true', help='Enable auto-reload')
    parser.add_argument('--workers', type=int, default=1, help='Number of workers')

    args = parser.parse_args()

    main(args.host, args.port, args.reload, args.workers)
