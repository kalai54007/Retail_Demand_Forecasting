# Retail Demand Forecasting

A machine learning and time-series forecasting project that predicts retail store sales for the next seven days using historical sales, store information, promotions and calendar features. The project compares three forecasting approaches and exposes the selected XGBoost model through a FastAPI REST API.

## Objectives

- Explore historical sales trends, seasonality, missing values and outliers.
- Create lag features and rolling averages without future data leakage.
- Compare Seasonal Naive, Random Forest and XGBoost models.
- Tune model hyperparameters and generate seven-day sales forecasts.
- Evaluate forecast performance and identify influential features.
- Serve predictions through a REST API.

## Dataset

The project uses the [Rossmann Store Sales dataset](https://www.kaggle.com/competitions/rossmann-store-sales/data).
The competition data files are not included in this repository. Download them from Kaggle
and place `train.csv`, `store.csv` and `test.csv` in the project root before running the
notebook or generating forecasts. Notebook outputs are cleared to avoid publishing
excerpts of the competition data.

| File | Description |
|---|---|
| `train.csv` | Historical daily store sales |
| `store.csv` | Store metadata and competition information |
| `test.csv` | Future store schedules, promotions and holidays |

The target variable is `Sales`. Customer counts are excluded because they are not known at forecast time.

## Technologies

Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, XGBoost, Joblib, FastAPI, Pydantic, Uvicorn and Google Colab.

## Project workflow

1. **Exploratory data analysis:** Inspect missing values, duplicates, sales trends, weekly and monthly seasonality, promotions, holidays and outliers.
2. **Preprocessing:** Merge store metadata, handle missing values, encode categorical variables and extract calendar features. Preserve genuine sales outliers and closed-store records.
3. **Feature engineering:** Create sales lags of 1, 7, 14 and 28 days and rolling means of 7, 14 and 28 days using only prior sales.
4. **Chronological splitting:** Reserve the final 28 calendar days for validation and fit preprocessing on training data only.
5. **Model training:** Train Seasonal Naive, Random Forest and XGBoost forecasting approaches.
6. **Validation and tuning:** Compare models using rolling seven-day validation windows and tune tree-model hyperparameters.
7. **Final forecasting:** Refit the selected model on available training history and generate forecasts for the next seven days.
8. **Deployment:** Save the XGBoost model in native JSON format and the preprocessing pipeline with Joblib; expose predictions through FastAPI.

## Models and evaluation

| Model | Description |
|---|---|
| Seasonal Naive | Uses sales from the same day of the previous week as a baseline. |
| Random Forest | Combines multiple decision trees to capture nonlinear relationships. |
| XGBoost | Uses gradient-boosted trees to improve predictive performance. Selected for API deployment. |

Evaluation metrics:

- **MAE:** Mean absolute difference between actual and predicted sales.
- **RMSE:** Root mean squared error, which penalizes larger errors more heavily.
- **WAPE:** Total absolute forecast error divided by total absolute actual sales, expressed as a percentage; undefined when the denominator is zero.

See the notebook for numerical model comparisons, actual-versus-predicted plots and feature importance analysis.

## Forecasting architecture

```mermaid
flowchart TD
    A[Historical sales and store metadata] --> B[EDA and feature engineering]
    B --> C[Chronological training and validation]
    C --> D[Model comparison and tuning]
    D --> E[Selected XGBoost model]
    E --> F[Saved model and preprocessing pipeline]
    G[API request: history and future schedules] --> H[Generate lag and rolling features]
    F --> I[Preprocess and predict daily sales]
    H --> I
    I --> J[Append prediction to history]
    J --> K{Seven days completed?}
    K -->|No| H
    K -->|Yes| L[JSON forecast response]
```

Recursive forecasting uses each day's predicted sales as historical input for subsequent days. Predictions are constrained to be nonnegative, and closed stores receive zero predicted sales.

## Project structure

```text
Retail_Demand_Forecasting/
├── Retail_Demand_Forecasting.ipynb
├── app.py
├── forecasting.py
├── requirements.txt
├── train.csv
├── store.csv
├── test.csv
├── seven_day_sales_forecast.csv
├── models/
│   ├── forecast_bundle.joblib
│   └── xgb_model.json
├── readme_assets/
│   ├── api-request.webp
│   ├── api-execution.webp
│   └── api-response.webp
└── README.md
```

## Installation and execution

Use Python 3.13 and the dependency versions recorded in `requirements.txt` to maintain compatibility with the training environment.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Download the dataset from Kaggle and place the CSV files in the project directory. If model artifacts are not included, run the notebook and export the trained model and preprocessing bundle into `models/`.

Start the API:

```powershell
.\.venv\Scripts\python.exe -m uvicorn app:app --reload
```

Open [Swagger UI](http://127.0.0.1:8000/docs).

## API endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Returns model information and forecast horizon. |
| POST | `/forecast` | Generates seven-day sales forecasts. |
| GET | `/docs` | Interactive Swagger documentation. |

### Request format

The request contains two arrays:

| Array | Required fields |
|---|---|
| `history` | `Store`, `Date`, `Sales` |
| `future` | `Store`, `Date`, `Open`, `Promo`, `StateHoliday`, `SchoolHoliday` |

Provide at least 28 consecutive historical days and exactly seven consecutive future days immediately following the last historical date for each requested store. Use ISO dates (`YYYY-MM-DD`), binary flags for `Open`, `Promo` and `SchoolHoliday`, and string holiday codes (`0`, `a`, `b`, `c`).

### API testing screenshots

**Request body**

![Swagger request body](readme_assets/api-request.webp)

**API execution**

![POST forecast request](readme_assets/api-execution.webp)

**Successful response — HTTP 200 OK**

![Successful seven-day forecast](readme_assets/api-response.webp)

### Sample forecast results

The following values are from the successful API test for Store 1, rounded to two decimal places for presentation. Only the four visible records are reproduced here; the API reports seven predictions in total.

| Date | Predicted sales |
|---|---:|
| 2015-08-01 | 4534.45 |
| 2015-08-02 | 0.00 |
| 2015-08-03 | 6098.89 |
| 2015-08-04 | 4938.67 |

## Limitations

- Recursive forecasts may accumulate errors across the forecast horizon.
- Forecasts depend on accurate future promotion, holiday and store-opening information.
- Unseen events and changing customer behavior may reduce forecast accuracy.
- Validation and hyperparameter selection use the same validation period, so reported validation metrics are not an independent final test estimate.
- The dataset contains historical sales rather than current retail conditions.
- A successful API response confirms inference works for the tested request, not the accuracy of every forecast.

## Conclusion

This project demonstrates an end-to-end retail demand forecasting workflow, from exploratory data analysis and time-series feature engineering to model comparison, recursive forecasting and API deployment. The deployed XGBoost model successfully returned seven sales predictions through FastAPI.

## Author

Kalai — Machine Learning and Deep Learning Assessment
