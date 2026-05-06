from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

from forecasting_service.config import settings
from forecasting_service.data import load_sales, weekly_state_sales
from forecasting_service.schemas import ForecastPoint, ForecastResponse, MetricsRow, TrainResponse
from forecasting_service.training import train_all


app = FastAPI(title="State Sales Forecasting API", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:5173", "http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
PACKAGE_STATIC_DIR = Path(__file__).parent / "static"
FRONTEND_DIST_DIR = Path(__file__).resolve().parents[2] / "frontend" / "dist"
STATIC_DIR = FRONTEND_DIST_DIR if FRONTEND_DIST_DIR.exists() else PACKAGE_STATIC_DIR

if (STATIC_DIR / "assets").exists():
    app.mount("/assets", StaticFiles(directory=STATIC_DIR / "assets"), name="assets")
app.mount("/static", StaticFiles(directory=PACKAGE_STATIC_DIR), name="static")


@lru_cache(maxsize=1)
def _registry() -> dict:
    path = settings.artifact_dir / "registry.json"
    if not path.exists():
        raise HTTPException(status_code=503, detail="Models are not trained. Run POST /train first.")
    return json.loads(path.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def _weekly_history() -> pd.DataFrame:
    raw = load_sales(settings.raw_data_path)
    return weekly_state_sales(raw)


@lru_cache(maxsize=128)
def _load_model(model_path: str):
    return joblib.load(model_path)


def _history_for_state(state: str) -> pd.DataFrame:
    weekly = _weekly_history()
    state_df = weekly[weekly["state"].str.lower() == state.lower()].sort_values("date")
    if state_df.empty:
        raise HTTPException(status_code=404, detail=f"Unknown state: {state}")
    return state_df.reset_index(drop=True)


def _forecast_points(state: str, model_info: dict, history: pd.DataFrame, weeks: int) -> list[ForecastPoint]:
    model_path = Path(model_info["path"])
    if not model_path.exists():
        raise HTTPException(status_code=503, detail=f"Model artifact missing: {model_path}")

    model = _load_model(str(model_path))
    preds = model.predict(history, weeks)
    dates = pd.date_range(history["date"].max() + pd.Timedelta(weeks=1), periods=weeks, freq="W-SUN")
    return [
        ForecastPoint(
            state=state,
            date=str(date.date()),
            prediction=max(float(pred), 0.0),
            model=model_info["model"],
        )
        for date, pred in zip(dates, preds, strict=True)
    ]


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/")
def root() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/favicon.ico", include_in_schema=False)
def favicon() -> Response:
    return Response(status_code=204)


@app.get("/api/info")
def api_info() -> dict:
    return {
        "service": "State Sales Forecasting API",
        "docs": "/docs",
        "health": "/health",
        "metrics": "/metrics",
        "forecast_one_state": "/forecast/California?weeks=8",
        "forecast_all_states": "/forecast?weeks=8",
    }


@app.get("/states", response_model=list[str])
def states() -> list[str]:
    return sorted(_registry().keys())


@app.get("/history")
def history(
    state: str | None = Query(default=None),
    limit: int | None = Query(default=None, ge=1, le=260),
) -> list[dict]:
    weekly = _weekly_history().sort_values(["state", "date"])
    if state:
        weekly = weekly[weekly["state"].str.lower() == state.lower()]
        if weekly.empty:
            raise HTTPException(status_code=404, detail=f"Unknown state: {state}")
    if limit:
        weekly = weekly.groupby("state", group_keys=False).tail(limit)
    rows = weekly.copy()
    rows["date"] = rows["date"].dt.strftime("%Y-%m-%d")
    return rows.to_dict(orient="records")


@app.post("/train", response_model=TrainResponse)
def train() -> TrainResponse:
    _registry.cache_clear()
    _weekly_history.cache_clear()
    _load_model.cache_clear()
    rows = train_all()
    return TrainResponse(trained_states=len({row["state"] for row in rows}), metrics=rows)


@app.get("/models")
def models() -> dict:
    return _registry()


@app.get("/metrics", response_model=list[MetricsRow])
def metrics() -> list[MetricsRow]:
    path = settings.artifact_dir / "metrics.csv"
    if not path.exists():
        raise HTTPException(status_code=503, detail="Metrics are not available. Run POST /train first.")
    rows = pd.read_csv(path)
    rows = rows.where(pd.notna(rows), None)
    return rows.to_dict(orient="records")


@app.get("/forecast/{state}", response_model=ForecastResponse)
def forecast_state(
    state: str,
    weeks: int = Query(default=8, ge=1, le=26),
) -> ForecastResponse:
    registry = _registry()
    match = next((name for name in registry if name.lower() == state.lower()), None)
    if match is None:
        raise HTTPException(status_code=404, detail=f"No trained model found for state: {state}")
    model_info = registry[match]
    history = _history_for_state(match)
    return ForecastResponse(
        horizon_weeks=weeks,
        forecasts=_forecast_points(match, model_info, history, weeks),
    )


@app.get("/forecast", response_model=ForecastResponse)
def forecast_all(weeks: int = Query(default=8, ge=1, le=26)) -> ForecastResponse:
    registry = _registry()
    weekly = _weekly_history()
    forecasts: list[ForecastPoint] = []
    for state, model_info in registry.items():
        history = weekly[weekly["state"].str.lower() == state.lower()].sort_values("date")
        if history.empty:
            continue
        forecasts.extend(_forecast_points(state, model_info, history.reset_index(drop=True), weeks))
    return ForecastResponse(horizon_weeks=weeks, forecasts=forecasts)
