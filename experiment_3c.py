from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "Experiment_3"
FEATURES = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"]


def load_dataset(filename: str) -> pd.DataFrame:
    frame = pd.read_csv(BASE / filename)
    frame = frame.copy()
    for column in ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]:
        frame.loc[frame[column] == 0, column] = np.nan
    return frame

"""Experiment 3C: multiple regression of BMI using Glucose, BloodPressure, and Age."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split


OUTPUT = BASE / "3C_Multiple_Regression" / "output" / "experiment_3c_output.txt"
RESULTS = BASE / "3C_Multiple_Regression" / "results"
RESULTS.mkdir(parents=True, exist_ok=True)
features = ["Glucose", "BloodPressure", "Age"]
rows = []
lines = ["EXPERIMENT 3C - MULTIPLE REGRESSION ANALYSIS"]

for dataset, filename in [("UCI-compatible diabetes", "uci_diabetes.csv"), ("Pima Indians", "pima_indians_diabetes.csv")]:
    frame = load_dataset(filename)[features + ["BMI"]].dropna()
    x_train, x_test, y_train, y_test = train_test_split(frame[features], frame["BMI"], test_size=0.2, random_state=42)
    model = LinearRegression().fit(x_train, y_train)
    predictions = model.predict(x_test)
    score = r2_score(y_test, predictions)
    rows.append({
        "dataset": dataset,
        "target": "BMI",
        "features": "|".join(features),
        "n_rows": len(frame),
        "r2": score,
        "intercept": model.intercept_,
        "coef_glucose": model.coef_[0],
        "coef_blood_pressure": model.coef_[1],
        "coef_age": model.coef_[2],
    })
    plt.figure(figsize=(7, 5))
    plt.scatter(y_test, predictions, alpha=0.65, color="#7c3aed")
    lo, hi = min(y_test.min(), predictions.min()), max(y_test.max(), predictions.max())
    plt.plot([lo, hi], [lo, hi], "--", color="#111827")
    plt.xlabel("Actual BMI")
    plt.ylabel("Predicted BMI")
    plt.title(f"{dataset}: multiple regression")
    plt.tight_layout()
    plt.savefig(RESULTS / ("multiple_regression_" + ("uci" if dataset.startswith("UCI") else "pima") + ".png"), dpi=160)
    plt.close()
    lines.append(f"{dataset}: R2={score:.6f}; rows={len(frame)}; coefficients={model.coef_.tolist()}; intercept={model.intercept_:.6f}")

pd.DataFrame(rows).to_csv(RESULTS / "multiple_regression_results.csv", index=False)
lines += ["", "Result: BMI was predicted from Glucose, BloodPressure, and Age using a train/test split and evaluated with R2."]
OUTPUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
