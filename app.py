from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from datetime import date
from typing import Literal

import pandas as pd

from forecasting import generate_forecast, model_name

app = FastAPI(
    title="Retail Demand Forecasting API",
    description="Predict retail sales for the next seven days",
    version="1.0.0"
)

class HistoricalSales(BaseModel):

    Store: int = Field(gt=0)
    Date: date
    Sales: float = Field(ge=0, allow_inf_nan=False)


class FutureStoreData(BaseModel):

    Store: int = Field(gt=0)
    Date: date
    Open: Literal[0, 1]
    Promo: Literal[0, 1]
    StateHoliday: Literal["0", "a", "b", "c"]
    SchoolHoliday: Literal[0, 1]


class ForecastRequest(BaseModel):

    history: list[HistoricalSales] = Field(min_length=1)
    future: list[FutureStoreData] = Field(min_length=7)

@app.get("/")
def home():

    return {
        "message": "Retail Demand Forecasting API",
        "model": model_name,
        "forecast_horizon": 7
    }

@app.post("/forecast")
def forecast_sales(request: ForecastRequest):

    history = pd.DataFrame([
        record.model_dump()
        for record in request.history
    ])

    future = pd.DataFrame([
        record.model_dump()
        for record in request.future
    ])

    history["Date"] = pd.to_datetime(history["Date"])
    future["Date"] = pd.to_datetime(future["Date"])

    # Check duplicate records
    for data in [history, future]:

        if data.duplicated(["Store", "Date"]).any():

            raise HTTPException(
                status_code=400,
                detail="Duplicate store-date records"
            )

    # Validate each store's forecast period
    for store_id, group in future.groupby("Store"):

        store_history = history[
            history["Store"] == store_id
        ]

        if store_history.empty:

            raise HTTPException(
                status_code=400,
                detail=f"No history for store {store_id}"
            )

        last_date = store_history["Date"].max()

        required_history = pd.date_range(
            end=last_date,
            periods=28,
            freq="D"
        )

        if not required_history.isin(
            store_history["Date"]
        ).all():

            raise HTTPException(
                status_code=400,
                detail=f"Store {store_id} requires 28 consecutive days of history"
            )

        expected_dates = pd.date_range(
            start=last_date + pd.Timedelta(days=1),
            periods=7,
            freq="D"
        )

        actual_dates = pd.DatetimeIndex(
            group["Date"].sort_values()
        )

        if not actual_dates.equals(expected_dates):

            raise HTTPException(
                status_code=400,
                detail=f"Invalid forecast dates for store {store_id}"
            )

    try:

        predictions = generate_forecast(
            history,
            future
        )

        return {
            "model": model_name,
            "forecast_horizon": 7,
            "total_predictions": len(predictions),
            "predictions": predictions.to_dict(
                orient="records"
            )
        }

    except ValueError as error:

        raise HTTPException(
            status_code=400,
            detail=str(error)
        )