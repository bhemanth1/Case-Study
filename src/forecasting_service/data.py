from __future__ import annotations

from pathlib import Path

import holidays
import numpy as np
import pandas as pd


REQUIRED_COLUMNS = {"State", "Date", "Total"}


def _parse_mixed_dates(series: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")
    from_serial = pd.to_datetime(numeric, unit="D", origin="1899-12-30", errors="coerce")
    from_text = pd.to_datetime(series, dayfirst=True, errors="coerce")
    return from_serial.fillna(from_text)


def load_sales(path: Path) -> pd.DataFrame:
    df = pd.read_excel(path)
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")

    df = df.copy()
    df["date"] = _parse_mixed_dates(df["Date"])
    df["state"] = df["State"].astype(str).str.strip()
    df["sales"] = pd.to_numeric(df["Total"], errors="coerce")
    df = df.dropna(subset=["date", "state"])
    df["sales"] = df["sales"].fillna(0.0)
    return df[["state", "date", "sales"]]


def weekly_state_sales(df: pd.DataFrame) -> pd.DataFrame:
    work = df.copy()
    work["date"] = work["date"].dt.to_period("W-SUN").dt.end_time.dt.normalize()
    weekly = (
        work.groupby(["state", "date"], as_index=False)["sales"]
        .sum()
        .sort_values(["state", "date"])
    )

    completed = []
    for state, group in weekly.groupby("state", sort=False):
        idx = pd.date_range(group["date"].min(), group["date"].max(), freq="W-SUN")
        state_df = group.set_index("date").reindex(idx)
        state_df["state"] = state
        state_df["sales"] = state_df["sales"].interpolate(limit_direction="both").fillna(0.0)
        completed.append(state_df.rename_axis("date").reset_index())

    return pd.concat(completed, ignore_index=True)[["state", "date", "sales"]]


def add_time_features(df: pd.DataFrame, country: str = "US") -> pd.DataFrame:
    out = df.sort_values(["state", "date"]).copy()
    cal = holidays.country_holidays(country)
    out["day_of_week"] = out["date"].dt.dayofweek
    out["month"] = out["date"].dt.month
    out["year"] = out["date"].dt.year
    out["weekofyear"] = out["date"].dt.isocalendar().week.astype(int)
    out["is_holiday"] = out["date"].dt.date.map(lambda d: int(d in cal))

    for lag in (1, 7, 30):
        out[f"lag_{lag}"] = out.groupby("state")["sales"].shift(lag)

    shifted = out.groupby("state")["sales"].shift(1)
    for window in (4, 8, 12):
        rolling = shifted.groupby(out["state"]).rolling(window)
        out[f"rolling_mean_{window}"] = rolling.mean().reset_index(0, drop=True)
        out[f"rolling_std_{window}"] = rolling.std().reset_index(0, drop=True)

    feature_cols = [c for c in out.columns if c not in {"state", "date", "sales"}]
    out[feature_cols] = out.groupby("state")[feature_cols].bfill().fillna(0.0)
    out["sales"] = out["sales"].astype(float)
    return out


FEATURE_COLUMNS = [
    "day_of_week",
    "month",
    "year",
    "weekofyear",
    "is_holiday",
    "lag_1",
    "lag_7",
    "lag_30",
    "rolling_mean_4",
    "rolling_std_4",
    "rolling_mean_8",
    "rolling_std_8",
    "rolling_mean_12",
    "rolling_std_12",
]


def future_feature_frame(history: pd.DataFrame, horizon: int, country: str = "US") -> pd.DataFrame:
    rows = history[["state", "date", "sales"]].copy()
    states = rows["state"].unique()
    for state in states:
        last_date = rows.loc[rows["state"] == state, "date"].max()
        future_dates = pd.date_range(
            last_date + pd.Timedelta(weeks=1),
            periods=horizon,
            freq="W-SUN",
        )
        rows = pd.concat(
            [
                rows,
                pd.DataFrame({"state": state, "date": future_dates, "sales": np.nan}),
            ],
            ignore_index=True,
        )
    featured = add_time_features(rows, country)
    return featured[featured["sales"].isna()].copy()
