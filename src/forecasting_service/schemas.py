from pydantic import BaseModel, Field


class ForecastPoint(BaseModel):
    state: str
    date: str
    prediction: float
    model: str


class ForecastResponse(BaseModel):
    horizon_weeks: int
    forecasts: list[ForecastPoint]


class MetricsRow(BaseModel):
    state: str
    model: str
    mae: float
    rmse: float
    mape: float | None = None
    selected: bool = False


class TrainResponse(BaseModel):
    trained_states: int
    metrics: list[MetricsRow] = Field(default_factory=list)

