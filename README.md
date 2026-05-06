# State Sales Forecasting Service

End-to-end forecasting system for the assignment: it forecasts the next 8 weeks of sales for each state, compares SARIMA, Prophet, XGBoost with lag features, and LSTM, then exposes the selected model through a REST API.

## Dataset

The shared Excel file has been downloaded to:

`data/raw/sales_dataset.xlsx`

Observed columns:

| Column | Meaning |
| --- | --- |
| `State` | State-level forecast key |
| `Date` | Historical date, mixed between Excel serials and `dd-mm-yyyy` strings |
| `Total` | Sales value |
| `Category` | Product category, currently `Beverages` |

Observed dataset profile: 8,084 rows, 43 states, 188 distinct dates, from 2019-01-12 to 2023-12-03.

The loader normalizes mixed date formats, converts sales to numeric values, aggregates to weekly state-level sales, and fills missing weekly dates per state.

## Feature Engineering

Implemented in `src/forecasting_service/data.py`:

- Lag features: `lag_1`, `lag_7`, `lag_30`
- Rolling mean and standard deviation: 4, 8, and 12 week windows
- Calendar features: day of week, month, year, ISO week
- Holiday flag using the `holidays` package
- Time-series validation split, using the final 8 weeks for validation

## Models

Implemented in `src/forecasting_service/models.py`:

- SARIMA via `statsmodels`
- Prophet via `prophet`
- XGBoost with lag and rolling features
- LSTM via TensorFlow/Keras

Each state is trained independently. The model with the lowest validation RMSE is saved as the production model for that state.

## Run Locally

First move into the project folder. The files are not directly under `C:\Users\hi\Documents\Casestudy_Microgcc`.

```powershell
cd C:\Users\hi\Documents\Casestudy_Microgcc\2026-05-06\https-docs-google-com-spreadsheets-d
```

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Alternative editable install:

```bash
pip install -e ".[dev]"
```

Train models:

```bash
python -m forecasting_service.training
```

Start the API:

```bash
uvicorn forecasting_service.api:app --reload
```

Open the dashboard:

```text
http://127.0.0.1:8000/
```

Open API docs:

```text
http://127.0.0.1:8000/docs
```

## Frontend Dashboard

The React dashboard lives in `frontend/` and consumes the FastAPI endpoints directly. Run it in development with:

```bash
cd frontend
npm install
npm run dev
```

Production builds are served by FastAPI from `frontend/dist` when that folder exists:

```bash
cd frontend
npm run build
cd ..
uvicorn forecasting_service.api:app --reload
```

It includes:

- API health and trained model summary
- State selector and forecast horizon input
- One-state and all-state forecast output from the deployed best model
- Best-model metrics table filtered by state
- Historical trend, seasonality, lag-feature contract, CSV export, and API playground

## API

Health check:

```bash
curl http://127.0.0.1:8000/health
```

Train all state models:

```bash
curl -X POST http://127.0.0.1:8000/train
```

Forecast one state:

```bash
curl "http://127.0.0.1:8000/forecast/California?weeks=8"
```

Forecast all states:

```bash
curl "http://127.0.0.1:8000/forecast?weeks=8"
```

Compare model metrics:

```bash
curl http://127.0.0.1:8000/metrics
```

Weekly state history:

```bash
curl "http://127.0.0.1:8000/history?state=California&limit=16"
```

## Architecture

```mermaid
flowchart LR
    A["Excel dataset"] --> B["Loader and date normalization"]
    B --> C["Weekly state aggregation"]
    C --> D["Feature engineering"]
    D --> E["Time-series validation split"]
    E --> F["SARIMA"]
    E --> G["Prophet"]
    E --> H["XGBoost lag model"]
    E --> I["LSTM"]
    F --> J["RMSE comparison"]
    G --> J
    H --> J
    I --> J
    J --> K["Best model registry"]
    K --> L["FastAPI forecast endpoints"]
```

## Suggested Short Video Script

1. Show the dataset and explain the goal: forecast next 8 weeks of sales for each state.
2. Walk through `data.py`: mixed date handling, weekly aggregation, missing date filling, lag and rolling features.
3. Walk through `models.py`: SARIMA, Prophet, XGBoost, and LSTM are trained per state.
4. Show `training.py`: final 8 weeks validation, RMSE-based model selection, saved registry.
5. Run `POST /train` from Swagger UI.
6. Run `/forecast/California?weeks=8` and `/forecast?weeks=8`.
7. End with metrics and explain that the API serves the selected best model per state.

