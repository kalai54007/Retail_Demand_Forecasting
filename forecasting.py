
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from xgboost import XGBRegressor


# --------------------------------------------------
# 1. Load model and preprocessing pipeline
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

bundle = joblib.load(
    BASE_DIR / "models" / "forecast_bundle.joblib"
)

model_name = bundle["model_name"]
preprocessor = bundle["preprocessor"]
feature_columns = bundle["feature_columns"]
categorical_features = bundle["categorical_features"]

model = XGBRegressor()

model.load_model(
    BASE_DIR / "models" / "xgb_model.json"
)

stores = pd.read_csv(
    BASE_DIR / "store.csv"
)


# --------------------------------------------------
# 2. Prepare future data
# --------------------------------------------------

def prepare_future_data(future):

    future = future.copy()

    future["Date"] = pd.to_datetime(future["Date"])

    # Merge store information
    future = future.merge(
        stores,
        on="Store",
        how="left",
        validate="many_to_one",
        indicator=True
    )

    if (future["_merge"] != "both").any():
        raise ValueError("Unknown store ID")

    future = future.drop(columns=["_merge"])

    # Handle missing competition distance
    future["CompetitionDistanceMissing"] = (
        future["CompetitionDistance"].isna().astype(int)
    )

    # Handle missing values
    columns = [
        "CompetitionOpenSinceMonth",
        "CompetitionOpenSinceYear",
        "Promo2SinceWeek",
        "Promo2SinceYear"
    ]

    future[columns] = future[columns].fillna(0)

    future["PromoInterval"] = (
        future["PromoInterval"].fillna("None")
    )

    # Convert categorical columns
    for col in categorical_features:
        future[col] = future[col].astype(str)

    # Extract date features
    future["Year"] = future["Date"].dt.year

    future["Month"] = future["Date"].dt.month

    future["Day"] = future["Date"].dt.day

    future["DayOfWeek"] = (
        future["Date"].dt.dayofweek + 1
    )

    future["WeekOfYear"] = (
        future["Date"].dt.isocalendar().week.astype(int)
    )

    future["Quarter"] = future["Date"].dt.quarter

    future["IsWeekend"] = (
        future["Date"].dt.dayofweek >= 5
    ).astype(int)

    return future


# --------------------------------------------------
# 3. Recursive forecasting
# --------------------------------------------------

def recursive_forecast(model, future_data, history):

    history = history.copy()

    history["Date"] = pd.to_datetime(history["Date"])

    future_data = future_data.sort_values(
        ["Date", "Store"]
    )

    predictions = []

    # Predict one day at a time
    for date in future_data["Date"].unique():

        date = pd.Timestamp(date)

        day_data = future_data[
            future_data["Date"] == date
        ].copy()

        # ------------------------------------------
        # Generate lag features
        # ------------------------------------------

        for lag in [1, 7, 14, 28]:

            past_date = date - pd.Timedelta(days=lag)

            past_sales = history[
                history["Date"] == past_date
            ].set_index("Store")["Sales"]

            day_data[f"Sales_Lag_{lag}"] = (
                day_data["Store"].map(past_sales)
            )

        # ------------------------------------------
        # Generate rolling average features
        # ------------------------------------------

        for window in [7, 14, 28]:

            start_date = date - pd.Timedelta(
                days=window
            )

            recent_sales = history[
                (history["Date"] >= start_date) &
                (history["Date"] < date)
            ]

            grouped = recent_sales.groupby(
                "Store"
            )["Sales"]

            rolling_mean = grouped.mean().where(
                grouped.count() >= window
            )

            day_data[f"Rolling_Mean_{window}"] = (
                day_data["Store"].map(rolling_mean)
            )

        # Check required historical features
        historical_features = [
            "Sales_Lag_1",
            "Sales_Lag_7",
            "Sales_Lag_14",
            "Sales_Lag_28",
            "Rolling_Mean_7",
            "Rolling_Mean_14",
            "Rolling_Mean_28"
        ]

        if day_data[historical_features].isna().any().any():
            raise ValueError(
                "Insufficient historical sales data"
            )

        # ------------------------------------------
        # Apply preprocessing
        # ------------------------------------------

        X_day = preprocessor.transform(
            day_data[feature_columns]
        )

        # ------------------------------------------
        # Predict sales using XGBoost
        # ------------------------------------------

        predicted_sales = model.predict(X_day)

        # Prevent negative sales predictions
        predicted_sales = np.maximum(
            predicted_sales, 0
        )

        # Closed stores have zero sales
        predicted_sales = np.where(
            day_data["Open"] == 0,
            0,
            predicted_sales
        )

        day_data["Predicted_Sales"] = predicted_sales

        # Store predictions
        predictions.append(
            day_data[
                ["Store", "Date", "Predicted_Sales"]
            ]
        )

        # ------------------------------------------
        # Add predictions to historical data
        # ------------------------------------------

        new_history = day_data[
            ["Store", "Date", "Predicted_Sales"]
        ].rename(
            columns={"Predicted_Sales": "Sales"}
        )

        history = pd.concat(
            [history, new_history],
            ignore_index=True
        )

    # Combine all seven days of predictions
    return pd.concat(
        predictions,
        ignore_index=True
    )


# --------------------------------------------------
# 4. Main forecast generation function
# --------------------------------------------------

def generate_forecast(history, future):

    history = history.copy()
    future = future.copy()

    # Convert date columns
    history["Date"] = pd.to_datetime(
        history["Date"]
    )

    future["Date"] = pd.to_datetime(
        future["Date"]
    )

    # Prepare future features
    future = prepare_future_data(future)

    # Generate recursive predictions
    forecast = recursive_forecast(
        model,
        future,
        history
    )

    # Validate predictions
    if not np.isfinite(
        forecast["Predicted_Sales"]
    ).all():

        raise ValueError(
            "Invalid sales predictions generated"
        )

    # Round predicted sales
    forecast["Predicted_Sales"] = (
        forecast["Predicted_Sales"].round(2)
    )

    # Convert dates into JSON-compatible strings
    forecast["Date"] = (
        forecast["Date"].dt.strftime("%Y-%m-%d")
    )

    return forecast
