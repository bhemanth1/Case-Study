from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd

from forecasting_service.config import settings
from forecasting_service.data import add_time_features, load_sales, weekly_state_sales
from forecasting_service.metrics import regression_metrics
from forecasting_service.models import SeasonalNaiveModel, candidate_models


def train_all(
    raw_data_path: Path = settings.raw_data_path,
    artifact_dir: Path = settings.artifact_dir,
    validation_weeks: int = settings.validation_weeks,
) -> list[dict]:
    artifact_dir.mkdir(parents=True, exist_ok=True)
    Path("data/processed").mkdir(parents=True, exist_ok=True)
    raw = load_sales(raw_data_path)
    weekly = weekly_state_sales(raw)
    featured = add_time_features(weekly, settings.country_holidays)
    weekly.to_csv("data/processed/weekly_state_sales.csv", index=False)

    registry: dict[str, dict] = {}
    metrics_rows: list[dict] = []

    for state, state_df in featured.groupby("state", sort=True):
        state_df = state_df.sort_values("date").reset_index(drop=True)
        if len(state_df) < settings.min_train_points + validation_weeks:
            continue

        train = state_df.iloc[:-validation_weeks].copy()
        valid = state_df.iloc[-validation_weeks:].copy()
        scores = []

        for model in candidate_models(settings.country_holidays):
            try:
                fitted = model.fit(train)
                pred = fitted.predict(train, validation_weeks)
            except Exception as exc:
                fitted = SeasonalNaiveModel().fit(train)
                pred = fitted.predict(train, validation_weeks)
                model.name = f"{model.name}_failed_fallback"
                print(f"{state} {model.name}: {exc}")

            metric = regression_metrics(valid["sales"], pred)
            row = {"state": state, "model": model.name, **metric, "selected": False}
            scores.append((metric["rmse"], model.name, fitted, row))

        _, best_name, best_model, best_row = min(scores, key=lambda item: item[0])
        best_row["selected"] = True
        metrics_rows.extend(item[3] for item in scores)

        full_model = type(best_model)()
        try:
            full_model.fit(state_df)
        except Exception:
            full_model = best_model

        model_path = artifact_dir / f"{state.replace(' ', '_').lower()}.joblib"
        joblib.dump(full_model, model_path)
        registry[state] = {"model": best_name, "path": str(model_path)}

    (artifact_dir / "registry.json").write_text(json.dumps(registry, indent=2), encoding="utf-8")
    pd.DataFrame(metrics_rows).to_csv(artifact_dir / "metrics.csv", index=False)
    return metrics_rows


if __name__ == "__main__":
    rows = train_all()
    print(f"trained model candidates: {len(rows)}")
