# stockAI

stockAI is a local TCS stock exploration project with a FastAPI service and a browser dashboard. It provides a three-class HOLD/BUY/SELL signal model and a next-day price regression model.

## Run locally

Python 3.10 or newer is required. From the project directory:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
python scripts/serve.py
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000) for the dashboard. The API schema is at [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs).

The dashboard loads required inputs from model metadata. **Fill example** generates new sample values for the selected model; it does not fetch live market data.

## Deploy on Render

The repository includes a Render Blueprint in `render.yaml`. In the Render dashboard, create a new Blueprint and connect `Lavkush2004/stockAI_project`; Render will use the runtime-only dependencies in `requirements-api.txt` and start the API and dashboard together. The service is configured for Render's free plan, which may sleep after inactivity and can take about a minute to wake. It is intended for a demo, not production use. See [Render's free instance limitations](https://render.com/docs/free).

## API

- `GET /health` reports model availability and calibration/drift reference status.
- `GET /features` lists required input fields for both models.
- `GET /features/sample` returns a historical training row.
- `GET /model/info` returns model versions, metrics, and feature lists.
- `POST /predict/classification` accepts `{"features": { ... }}` and optional `return_probabilities` and `confidence_threshold` fields.
- `POST /predict/regression` accepts `{"features": { ... }}` and optional `return_interval` and `confidence_level` fields.

Every feature listed for the selected model must be provided. Responses include input drift information. Classification responses report whether probabilities were calibrated; the checked-in calibrator is currently detected as degenerate, so the service falls back to base model probabilities and flags them as uncalibrated.

## Tests

```bash
pytest
```

## Project layout

- `stockai/` contains the FastAPI service, dashboard assets, data and feature utilities, configuration, and tests.
- `models/` contains training code and saved model artifacts.
- `pipeline/` contains training and prediction pipelines.
- `data/` contains the historical input data used by the project.
- `scripts/` contains local entry points.
