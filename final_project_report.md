# Final Project Report: State Sales Forecasting Service

> [!NOTE]
> **Author**: Student / Project Lead  
> **Course/Project**: State Sales Forecasting System  
> **Date**: May 2026

## 1. Project Overview & Objective

The primary objective of this project is to develop an end-to-end sales forecasting system that predicts the next 8 weeks of sales for each individual state. The system is designed to ingest historical sales data, clean and engineer relevant features, and dynamically train multiple machine learning and statistical models (SARIMA, Prophet, XGBoost, LSTM). It automatically selects the best performing model per state based on validation Root Mean Squared Error (RMSE) and deploys it via a robust REST API, complete with a frontend dashboard for user interaction.

---

## 2. System Architecture

The following flowchart illustrates the complete end-to-end data pipeline, training process, and deployment architecture of the forecasting service.

```mermaid
flowchart TD
    A["Excel Dataset (Raw Sales)"] --> B["Loader & Date Normalization"]
    B --> C["Weekly State Aggregation"]
    C --> D["Feature Engineering (Lags, Rolling, Calendar)"]
    D --> E["Time-Series Validation Split (Last 8 Weeks)"]
    
    E --> F["SARIMA"]
    E --> G["Prophet"]
    E --> H["XGBoost (Lag Model)"]
    E --> I["LSTM"]
    
    F --> J["RMSE Comparison & Evaluation"]
    G --> J
    H --> J
    I --> J
    
    J --> K["Best Model Registry (Per State)"]
    K --> L["FastAPI Forecast Endpoints"]
    L --> M["React/HTML Dashboard UI"]
```

---

## 3. Data Processing & Feature Engineering

The dataset consists of 8,084 rows of historical sales data across 43 states, ranging from 2019 to 2023. Real-world data quality issues were addressed:
- **Date Normalization**: The system effectively handles mixed date formats (both Excel serial dates and standard strings).
- **Aggregation**: Data is aggregated to weekly sales using `W-SUN` frequency.
- **Imputation**: Missing weekly dates for any state are safely interpolated.

**Feature Engineering:**
We engineered critical temporal features to capture patterns without causing data leakage:
- **Lag Features**: `lag_1`, `lag_7`, `lag_30`
- **Rolling Windows**: Rolling mean and standard deviation over 4, 8, and 12-week windows.
- **Calendar & Holiday Flags**: Extracted Day of Week, Month, Year, ISO Week, and integrated the `holidays` package.

---

## 4. Forecasting Models & Implementation Details

Four mandatory model families are implemented independently for each state. A seasonal naive fallback ensures the system is resilient to individual model failures. 

### Model Import Code Lines

Below are the key import statements utilized in the `models.py` module to instantiate the various forecasting algorithms:

```python
# SARIMA implementation imports
from statsmodels.tsa.statespace.sarimax import SARIMAX

# Prophet implementation imports
from prophet import Prophet

# XGBoost implementation imports
from xgboost import XGBRegressor

# LSTM implementation imports
import tensorflow as tf
from sklearn.preprocessing import MinMaxScaler
```

### Model Summaries
1. **SARIMA**: Implemented with `statsmodels` using standard autoregressive and seasonal moving average components.
2. **Prophet**: Developed by Meta, used here with yearly seasonality enabled.
3. **XGBoost**: Tree-based model predicting recursively. It heavily leverages the engineered lag and rolling features.
4. **LSTM**: Sequence learning via TensorFlow/Keras with a defined lookback window of 12 weeks.

---

## 5. Training & Model Selection

To prevent data leakage, we utilized a strict **time-series validation split**, reserving the final 8 weeks of data purely for validation. 

- Each state is modeled individually.
- Candidates are evaluated using MAE, RMSE, and MAPE.
- **Selection**: The model with the absolute lowest RMSE for a specific state is registered in `registry.json` as the production model.
- Over 172 model candidates (43 states x 4 models) were trained and evaluated during the pipeline execution.

---

## 6. Backend API & Execution

The service is exposed via **FastAPI**. It handles model caching and serves the predictions.

### API Documentation (Swagger UI)
The API documentation allows developers to interact with the endpoints directly.

![Swagger API Docs](C:/Users/hi/.gemini/antigravity/brain/f44734b5-a5c2-4f69-bd51-f496f224ce70/scratch/screenshots/02_swagger_api_docs.png)

### Metrics Output
Calling the `/metrics` endpoint returns the evaluation metrics for the different models across states.

![Metrics API Response](C:/Users/hi/.gemini/antigravity/brain/f44734b5-a5c2-4f69-bd51-f496f224ce70/scratch/screenshots/03_metrics_api_response.png)

### Single State Forecast
Calling `/forecast/California?weeks=8` provides the 8-week horizon for a specific state.

![California Forecast API Response](C:/Users/hi/.gemini/antigravity/brain/f44734b5-a5c2-4f69-bd51-f496f224ce70/scratch/screenshots/04_california_forecast_api_response.png)

### All States Forecast
Calling `/forecast?weeks=8` provides batch predictions across all 43 states.

![All States Forecast API Response](C:/Users/hi/.gemini/antigravity/brain/f44734b5-a5c2-4f69-bd51-f496f224ce70/scratch/screenshots/04_forecast_all_states_api_response.png)

---

## 7. Frontend Dashboard

A user-friendly dashboard provides immediate business value. It is served directly by the FastAPI backend, utilizing inline SVGs for charts to minimize external dependencies.

![Dashboard Home](C:/Users/hi/.gemini/antigravity/brain/f44734b5-a5c2-4f69-bd51-f496f224ce70/scratch/screenshots/01_dashboard_home.png)

**Features:**
- State selection dropdown and horizon input.
- Real-time visualization of historical trends and future predictions.
- Dynamic tables displaying model performance metrics and raw forecast data.
- CSV export functionality.

---

## 8. Setup & Execution Commands

To reproduce the project locally from start to finish, the following commands are executed:

**1. Environment Setup**
```powershell
cd C:\Users\hi\Documents\Casestudy_Microgcc\2026-05-06\https-docs-google-com-spreadsheets-d
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

**2. Model Training**
```powershell
python -m forecasting_service.training
```

**3. Start the API Server & Dashboard**
```powershell
python -m uvicorn forecasting_service.api:app --reload
```

**4. Accessing the Services**
- **Dashboard**: `http://127.0.0.1:8000/`
- **Swagger API Docs**: `http://127.0.0.1:8000/docs`

---

## 9. Conclusion

This project successfully demonstrates a full lifecycle implementation of an AI-driven forecasting application. By comparing multiple algorithms and dynamically selecting the best approach per state, the system achieves robust, accurate predictions. The integration of a high-performance FastAPI backend and a clean, accessible dashboard proves its readiness for production deployments.
