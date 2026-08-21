"""Experiment 5B: build and validate logistic regression models for diabetes Outcome."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "Experiment_5"
OUTPUT = BASE / "5B_Logistic_Models" / "output" / "experiment_5b_output.txt"
RESULTS = BASE / "5B_Logistic_Models" / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

FEATURES = ["Glucose", "BloodPressure", "BMI"]
TARGET = "Outcome"


def load_dataset(filename: str) -> pd.DataFrame:
    frame = pd.read_csv(BASE / filename).copy()
    for column in ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]:
        frame.loc[frame[column] == 0, column] = np.nan
    return frame


rows = []
lines = [
    "EXPERIMENT 5B - BUILDING AND VALIDATING LOGISTIC MODELS",
    "Features: Glucose, BloodPressure, BMI",
    "Target: Outcome (0 = no diabetes, 1 = diabetes)",
    "Split: 80% train / 20% test, stratified, random_state=42",
    "",
    f"{'Dataset':<22}{'Accuracy':>12}{'Precision':>12}{'Recall':>12}{'F1 Score':>12}",
]

for dataset, filename, slug in [
    ("UCI Diabetes", "uci_diabetes.csv", "uci"),
    ("Pima Indians", "pima_indians_diabetes.csv", "pima"),
]:
    frame = load_dataset(filename)
    x = frame[FEATURES]
    y = frame[TARGET]
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42, stratify=y
    )
    model = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(max_iter=2000, random_state=42)),
        ]
    )
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)
    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(y_test, predictions, zero_division=0)
    recall = recall_score(y_test, predictions, zero_division=0)
    f1 = f1_score(y_test, predictions, zero_division=0)
    matrix = confusion_matrix(y_test, predictions)
    rows.append(
        {
            "dataset": dataset,
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
            "n_test": int(len(y_test)),
        }
    )
    lines.append(f"{dataset:<22}{accuracy:12.4f}{precision:12.4f}{recall:12.4f}{f1:12.4f}")
    lines.append(f"Confusion matrix ({dataset}): {matrix.tolist()}")

    plt.figure(figsize=(5.5, 4.5))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Predicted 0", "Predicted 1"],
        yticklabels=["Actual 0", "Actual 1"],
    )
    plt.title(f"{dataset}: Logistic Regression confusion matrix")
    plt.tight_layout()
    plt.savefig(RESULTS / f"confusion_matrix_{slug}.png", dpi=160)
    plt.close()

pd.DataFrame(rows).to_csv(RESULTS / "logistic_model_metrics.csv", index=False)
lines += [
    "",
    "Generated: logistic_model_metrics.csv, confusion_matrix_uci.png, confusion_matrix_pima.png",
    "Note: the bundled UCI and Pima files are identical, so classification metrics match. The lab-manual sample table (UCI 0.3000/0.3333/0.0769/0.1250; Pima 0.4000/0.4444/0.3636/0.4000) does not match these full 768-row files and a standard 80/20 split.",
    "Result: Logistic Regression models were trained to predict diabetes Outcome and evaluated with accuracy, precision, recall, F1-score, and confusion matrices.",
]
OUTPUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
