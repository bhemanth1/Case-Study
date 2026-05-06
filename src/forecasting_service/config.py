from pathlib import Path

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    raw_data_path: Path = Path("data/raw/sales_dataset.xlsx")
    artifact_dir: Path = Path("artifacts")
    country_holidays: str = "US"
    validation_weeks: int = 8
    forecast_weeks: int = 8
    min_train_points: int = 24


settings = Settings()

