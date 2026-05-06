from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from forecasting_service.data import FEATURE_COLUMNS, future_feature_frame


class ForecastModel(Protocol):
    name: str

    def fit(self, train: pd.DataFrame) -> "ForecastModel": ...

    def predict(self, history: pd.DataFrame, horizon: int) -> np.ndarray: ...


@dataclass
class SeasonalNaiveModel:
    name: str = "seasonal_naive"
    season_length: int = 52
    fallback_: float = 0.0
    values_: np.ndarray | None = None

    def fit(self, train: pd.DataFrame) -> "SeasonalNaiveModel":
        self.values_ = train["sales"].to_numpy(dtype=float)
        self.fallback_ = float(train["sales"].mean())
        return self

    def predict(self, history: pd.DataFrame, horizon: int) -> np.ndarray:
        values = self.values_ if self.values_ is not None else history["sales"].to_numpy(dtype=float)
        if len(values) >= self.season_length:
            base = values[-self.season_length :]
        else:
            base = values if len(values) else np.array([self.fallback_])
        return np.resize(base, horizon).astype(float)


@dataclass
class SarimaModel:
    name: str = "sarima"
    order: tuple[int, int, int] = (1, 1, 1)
    seasonal_order: tuple[int, int, int, int] = (1, 1, 1, 52)
    result_: object | None = None
    fallback_: SeasonalNaiveModel | None = None

    def fit(self, train: pd.DataFrame) -> "SarimaModel":
        self.fallback_ = SeasonalNaiveModel().fit(train)
        from statsmodels.tsa.statespace.sarimax import SARIMAX

        model = SARIMAX(
            train["sales"],
            order=self.order,
            seasonal_order=self.seasonal_order,
            enforce_stationarity=False,
            enforce_invertibility=False,
        )
        self.result_ = model.fit(disp=False)
        return self

    def predict(self, history: pd.DataFrame, horizon: int) -> np.ndarray:
        if self.result_ is None:
            return self.fallback_.predict(history, horizon)
        return np.asarray(self.result_.forecast(horizon), dtype=float)


@dataclass
class ProphetModel:
    name: str = "prophet"
    model_: object | None = None
    fallback_: SeasonalNaiveModel | None = None

    def fit(self, train: pd.DataFrame) -> "ProphetModel":
        self.fallback_ = SeasonalNaiveModel().fit(train)
        from prophet import Prophet

        df = train.rename(columns={"date": "ds", "sales": "y"})[["ds", "y"]]
        model = Prophet(yearly_seasonality=True, weekly_seasonality=False, daily_seasonality=False)
        model.fit(df)
        self.model_ = model
        return self

    def predict(self, history: pd.DataFrame, horizon: int) -> np.ndarray:
        if self.model_ is None:
            return self.fallback_.predict(history, horizon)
        future = self.model_.make_future_dataframe(periods=horizon, freq="W-SUN", include_history=False)
        return self.model_.predict(future)["yhat"].to_numpy(dtype=float)


@dataclass
class XGBoostLagModel:
    name: str = "xgboost_lag"
    model_: object | None = None
    country: str = "US"
    fallback_: SeasonalNaiveModel | None = None

    def fit(self, train: pd.DataFrame) -> "XGBoostLagModel":
        self.fallback_ = SeasonalNaiveModel().fit(train)
        from xgboost import XGBRegressor

        self.model_ = XGBRegressor(
            n_estimators=350,
            learning_rate=0.04,
            max_depth=3,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="reg:squarederror",
            random_state=42,
        )
        self.model_.fit(train[FEATURE_COLUMNS], train["sales"])
        return self

    def predict(self, history: pd.DataFrame, horizon: int) -> np.ndarray:
        if self.model_ is None:
            return self.fallback_.predict(history, horizon)
        work = history[["state", "date", "sales"]].copy()
        preds = []
        for _ in range(horizon):
            future = future_feature_frame(work, 1, self.country)
            yhat = float(self.model_.predict(future[FEATURE_COLUMNS])[0])
            preds.append(yhat)
            work = pd.concat(
                [work, future.assign(sales=yhat)[["state", "date", "sales"]]],
                ignore_index=True,
            )
        return np.asarray(preds, dtype=float)


@dataclass
class LSTMModel:
    name: str = "lstm"
    lookback: int = 12
    epochs: int = 40
    model_: object | None = None
    scaler_: MinMaxScaler | None = None
    fallback_: SeasonalNaiveModel | None = None

    def fit(self, train: pd.DataFrame) -> "LSTMModel":
        self.fallback_ = SeasonalNaiveModel().fit(train)
        import tensorflow as tf

        values = train["sales"].to_numpy(dtype=float).reshape(-1, 1)
        self.scaler_ = MinMaxScaler()
        scaled = self.scaler_.fit_transform(values)
        if len(scaled) <= self.lookback:
            return self
        x, y = [], []
        for i in range(self.lookback, len(scaled)):
            x.append(scaled[i - self.lookback : i])
            y.append(scaled[i])
        x_arr = np.asarray(x)
        y_arr = np.asarray(y)
        model = tf.keras.Sequential(
            [
                tf.keras.layers.Input(shape=(self.lookback, 1)),
                tf.keras.layers.LSTM(32),
                tf.keras.layers.Dense(16, activation="relu"),
                tf.keras.layers.Dense(1),
            ]
        )
        model.compile(optimizer="adam", loss="mse")
        model.fit(x_arr, y_arr, epochs=self.epochs, batch_size=8, verbose=0)
        self.model_ = model
        return self

    def predict(self, history: pd.DataFrame, horizon: int) -> np.ndarray:
        if self.model_ is None or self.scaler_ is None:
            return self.fallback_.predict(history, horizon)
        scaled = self.scaler_.transform(history["sales"].to_numpy(dtype=float).reshape(-1, 1)).ravel()
        window = list(scaled[-self.lookback :])
        if len(window) < self.lookback:
            return self.fallback_.predict(history, horizon)
        preds = []
        for _ in range(horizon):
            x = np.asarray(window[-self.lookback :], dtype=float).reshape(1, self.lookback, 1)
            yhat_scaled = float(self.model_.predict(x, verbose=0)[0, 0])
            window.append(yhat_scaled)
            preds.append(yhat_scaled)
        return self.scaler_.inverse_transform(np.asarray(preds).reshape(-1, 1)).ravel()


def candidate_models(country: str = "US") -> list[ForecastModel]:
    return [
        SarimaModel(),
        ProphetModel(),
        XGBoostLagModel(country=country),
        LSTMModel(),
    ]

