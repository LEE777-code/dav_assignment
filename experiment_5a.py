"""Experiment 5A: build and validate linear regression models for Age."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "Experiment_5"
OUTPUT = BASE / "5A_Linear_Models" / "output" / "experiment_5a_output.txt"
RESULTS = BASE / "5A_Linear_Models" / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

FEATURES = ["Glucose", "BloodPressure", "BMI"]
TARGET = "Age"


def load_dataset(filename: str) -> pd.DataFrame:
    frame = pd.read_csv(BASE / filename).copy()
    for column in ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]:
        frame.loc[frame[column] == 0, column] = np.nan
    return frame


rows = []
lines = [
    "EXPERIMENT 5A - BUILDING AND VALIDATING LINEAR MODELS",
    "Features: Glucose, BloodPressure, BMI",
    "Target: Age",
    "Split: 80% train / 20% test, random_state=42",
    "",
    f"{'Dataset':<28}{'R2 Score':>12}{'MSE':>14}{'MAE':>12}",
]

for dataset, filename, slug in [
    ("UCI Diabetes", "uci_diabetes.csv", "uci"),
    ("Pima Indians Diabetes", "pima_indians_diabetes.csv", "pima"),
]:
    frame = load_dataset(filename)
    x = frame[FEATURES]
    y = frame[TARGET]
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)
    model = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("regressor", LinearRegression()),
        ]
    )
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)
    r2 = r2_score(y_test, predictions)
    mse = mean_squared_error(y_test, predictions)
    mae = mean_absolute_error(y_test, predictions)
    rows.append({"dataset": dataset, "r2_score": r2, "mse": mse, "mae": mae, "n_test": int(len(y_test))})
    lines.append(f"{dataset:<28}{r2:12.4f}{mse:14.4f}{mae:12.4f}")

    plt.figure(figsize=(8, 5))
    plt.scatter(y_test, predictions, alpha=0.6, color="#2563eb", label="predicted vs actual")
    limits = [min(y_test.min(), predictions.min()), max(y_test.max(), predictions.max())]
    plt.plot(limits, limits, color="#dc2626", linestyle="--", label="ideal fit")
    plt.xlabel("Actual Age")
    plt.ylabel("Predicted Age")
    plt.title(f"{dataset}: Linear Regression validation")
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTS / f"linear_validation_{slug}.png", dpi=160)
    plt.close()

pd.DataFrame(rows).to_csv(RESULTS / "linear_model_metrics.csv", index=False)
lines += [
    "",
    "Generated: linear_model_metrics.csv, linear_validation_uci.png, linear_validation_pima.png",
    "Note: the bundled UCI and Pima files are identical in this repository, so the metrics match. The lab-manual sample table (UCI R2=-0.0566, MSE=372.0488, MAE=16.2474; Pima R2=0.0066, MSE=243.8358, MAE=13.3069) came from different source files.",
    "Result: Linear Regression models were built and validated with R2, MSE, and MAE for Age predicted from Glucose, BloodPressure, and BMI.",
]
OUTPUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
