"""Experiment 5C: time-series analysis and ARIMA forecast of Glucose."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.seasonal import seasonal_decompose


ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "Experiment_5"
OUTPUT = BASE / "5C_Time_Series" / "output" / "experiment_5c_output.txt"
RESULTS = BASE / "5C_Time_Series" / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")


def load_glucose_series() -> pd.Series:
    frame = pd.read_csv(BASE / "uci_diabetes.csv").copy()
    frame.loc[frame["Glucose"] == 0, "Glucose"] = np.nan
    values = frame["Glucose"].interpolate(limit_direction="both")
    index = pd.date_range("2020-01-01", periods=len(values), freq="D")
    return pd.Series(values.to_numpy(), index=index, name="Glucose")


series = load_glucose_series()

plt.figure(figsize=(12, 4))
plt.plot(series.index, series.values, color="#2563eb", linewidth=1)
plt.title("Time-series plot of Glucose values")
plt.xlabel("Date")
plt.ylabel("Glucose")
plt.tight_layout()
plt.savefig(RESULTS / "glucose_timeseries.png", dpi=160)
plt.close()

decomposition = seasonal_decompose(series, model="additive", period=7)
fig = decomposition.plot()
fig.set_size_inches(12, 8)
fig.suptitle("Seasonal decomposition of Glucose (period=7)", y=1.02)
fig.tight_layout()
fig.savefig(RESULTS / "seasonal_decomposition.png", dpi=160)
plt.close(fig)

smoothed = series.rolling(window=7, min_periods=1).mean()
plt.figure(figsize=(12, 4))
plt.plot(series.index, series.values, color="#93c5fd", linewidth=1, label="Glucose")
plt.plot(smoothed.index, smoothed.values, color="#dc2626", linewidth=2, label="7-day moving average")
plt.title("7-period moving-average smoothing")
plt.xlabel("Date")
plt.ylabel("Glucose")
plt.legend()
plt.tight_layout()
plt.savefig(RESULTS / "moving_average.png", dpi=160)
plt.close()

split_index = int(len(series) * 0.8)
train = series.iloc[:split_index]
test = series.iloc[split_index:]
model = ARIMA(train, order=(5, 1, 0))
fitted = model.fit()
forecast = fitted.forecast(steps=len(test))
forecast = pd.Series(forecast.to_numpy(), index=test.index, name="forecast")

plt.figure(figsize=(12, 4))
plt.plot(train.index, train.values, color="#6b7280", linewidth=1, label="train")
plt.plot(test.index, test.values, color="#2563eb", linewidth=1.5, label="actual test")
plt.plot(forecast.index, forecast.values, color="#dc2626", linewidth=1.5, label="ARIMA(5,1,0) forecast")
plt.title("ARIMA(5,1,0) Glucose forecast vs actual test values")
plt.xlabel("Date")
plt.ylabel("Glucose")
plt.legend()
plt.tight_layout()
plt.savefig(RESULTS / "arima_forecast.png", dpi=160)
plt.close()

forecast_frame = pd.DataFrame({"actual": test, "forecast": forecast})
forecast_frame.to_csv(RESULTS / "arima_forecast.csv")
pd.DataFrame(
    {
        "component": ["observed", "trend", "seasonal", "resid"],
        "mean": [
            float(decomposition.observed.mean()),
            float(decomposition.trend.dropna().mean()),
            float(decomposition.seasonal.mean()),
            float(decomposition.resid.dropna().mean()),
        ],
    }
).to_csv(RESULTS / "decomposition_summary.csv", index=False)

mse = mean_squared_error(test, forecast)
mae = mean_absolute_error(test, forecast)
lines = [
    "EXPERIMENT 5C - TIME SERIES ANALYSIS",
    f"Series length: {len(series)} daily Glucose observations from the UCI Diabetes file",
    "The diabetes table is not a true calendar time series; observations are treated as a sequential daily series for this lab procedure.",
    "",
    f"Train observations: {len(train)}",
    f"Test observations: {len(test)}",
    "ARIMA order: (5, 1, 0)",
    f"Forecast MSE: {mse:.4f}",
    f"Forecast MAE: {mae:.4f}",
    f"Trend mean (non-missing): {float(decomposition.trend.dropna().mean()):.4f}",
    f"Seasonal amplitude (max-min): {float(decomposition.seasonal.max() - decomposition.seasonal.min()):.4f}",
    "",
    "Generated: glucose_timeseries.png, seasonal_decomposition.png, moving_average.png, arima_forecast.png, arima_forecast.csv, decomposition_summary.csv",
    "Result: seasonal decomposition identified trend, seasonal, and residual components; 7-day moving-average smoothing reduced short-term fluctuations; ARIMA(5,1,0) forecasted the held-out Glucose values.",
]
OUTPUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
