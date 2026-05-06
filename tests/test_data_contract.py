from pathlib import Path

from forecasting_service.data import FEATURE_COLUMNS, add_time_features, load_sales, weekly_state_sales


def test_dataset_loads_and_feature_contract_is_present():
    raw = load_sales(Path("data/raw/sales_dataset.xlsx"))
    weekly = weekly_state_sales(raw)
    featured = add_time_features(weekly)

    assert {"state", "date", "sales"}.issubset(featured.columns)
    assert set(FEATURE_COLUMNS).issubset(featured.columns)
    assert featured["sales"].isna().sum() == 0

