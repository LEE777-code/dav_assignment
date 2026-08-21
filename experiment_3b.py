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

"""Experiment 3B: glucose/BMI linear regression and diabetes logistic regression."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import accuracy_score, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


OUTPUT = BASE / "3B_Bivariate_Regression" / "output" / "experiment_3b_output.txt"
RESULTS = BASE / "3B_Bivariate_Regression" / "results"
RESULTS.mkdir(parents=True, exist_ok=True)
rows = []
lines = ["EXPERIMENT 3B - BIVARIATE LINEAR AND LOGISTIC REGRESSION"]

for dataset, filename in [("UCI-compatible diabetes", "uci_diabetes.csv"), ("Pima Indians", "pima_indians_diabetes.csv")]:
    frame = load_dataset(filename)
    linear_frame = frame[["Glucose", "BMI"]].dropna()
    x_train, x_test, y_train, y_test = train_test_split(
        linear_frame[["Glucose"]], linear_frame["BMI"], test_size=0.2, random_state=42
    )
    linear = LinearRegression().fit(x_train, y_train)
    predictions = linear.predict(x_test)
    linear_r2 = r2_score(y_test, predictions)
    plt.figure(figsize=(8, 5))
    plt.scatter(linear_frame["Glucose"], linear_frame["BMI"], alpha=0.4, color="#2563eb", label="observed")
    x_line = np.linspace(linear_frame["Glucose"].min(), linear_frame["Glucose"].max(), 100)
    plt.plot(x_line, linear.predict(x_line.reshape(-1, 1)), color="#dc2626", label="linear fit")
    plt.xlabel("Glucose")
    plt.ylabel("BMI")
    plt.title(f"{dataset}: Glucose vs BMI")
    plt.legend()
    plt.tight_layout()
    plot_name = "linear_glucose_bmi_" + ("uci" if dataset.startswith("UCI") else "pima") + ".png"
    plt.savefig(RESULTS / plot_name, dpi=160)
    plt.close()
    rows.append({"dataset": dataset, "analysis": "linear_regression_glucose_to_bmi", "metric": "r2", "value": linear_r2})
    lines.append(f"{dataset} linear regression BMI from Glucose: R2={linear_r2:.6f}, coefficient={linear.coef_[0]:.6f}, intercept={linear.intercept_:.6f}")

    logistic_features = FEATURES
    logistic_frame = frame[logistic_features + ["Outcome"]].dropna()
    x_train, x_test, y_train, y_test = train_test_split(
        logistic_frame[logistic_features], logistic_frame["Outcome"], test_size=0.2, random_state=42, stratify=logistic_frame["Outcome"]
    )
    logistic = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=2000, random_state=42)),
        ]
    ).fit(x_train, y_train)
    accuracy = accuracy_score(y_test, logistic.predict(x_test))
    rows.append({"dataset": dataset, "analysis": "logistic_regression_diabetes_prediction", "metric": "accuracy", "value": accuracy})
    lines.append(f"{dataset} logistic regression diabetes prediction: accuracy={accuracy:.6f}, n_test={len(y_test)}")

pd.DataFrame(rows).to_csv(RESULTS / "regression_results.csv", index=False)
lines += ["", "Result: Glucose-to-BMI linear regression was evaluated with R2 and diabetes logistic regression with accuracy for both datasets."]
OUTPUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
