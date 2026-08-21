"""Experiment 4C: independent T-tests between the UCI and Pima diabetes files."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ttest_ind


ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "Experiment_4"
OUTPUT = BASE / "4C_T_Test" / "output" / "experiment_4c_output.txt"
RESULTS = BASE / "4C_T_Test" / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

ALPHA = 0.05
FEATURES = ["Glucose", "BloodPressure", "BMI"]


def load_dataset(filename: str) -> pd.DataFrame:
    frame = pd.read_csv(BASE / filename).copy()
    for column in ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]:
        frame.loc[frame[column] == 0, column] = np.nan
    return frame


uci = load_dataset("uci_diabetes.csv")
pima = load_dataset("pima_indians_diabetes.csv")
rows = []
lines = [
    "EXPERIMENT 4C - HYPOTHESIS TESTING: T-TEST",
    "Independent/unpaired T-test comparing UCI-compatible diabetes vs Pima Indians diabetes.",
    f"Significance level: {ALPHA}",
    "",
    f"{'Variable':<16}{'T-statistic':>14}{'P-value':>14}  {'Decision'}",
]

for feature in FEATURES:
    left = uci[feature].dropna()
    right = pima[feature].dropna()
    t_statistic, p_value = ttest_ind(left, right, equal_var=True)
    significant = p_value < ALPHA
    decision = "Significant difference" if significant else "No significant difference"
    rows.append(
        {
            "variable": feature,
            "uci_n": int(left.count()),
            "pima_n": int(right.count()),
            "uci_mean": float(left.mean()),
            "pima_mean": float(right.mean()),
            "t_statistic": float(t_statistic),
            "p_value": float(p_value),
            "alpha": ALPHA,
            "decision": decision,
        }
    )
    lines.append(f"{feature:<16}{t_statistic:14.6f}{p_value:14.6f}  {decision}")

pd.DataFrame(rows).to_csv(RESULTS / "ttest_results.csv", index=False)
lines += [
    "",
    "Generated: ttest_results.csv",
    "Note: the two bundled CSV files are public Pima-schema source mirrors and are identical in this repository, so the T-statistics are 0 and the p-values are 1. The lab-manual sample table (Glucose 0.153113 / 0.878467, BloodPressure 0.327451 / 0.743675, BMI -1.420795 / 0.156973) does not match these identical files.",
    "The manual's written Blood Pressure conclusion also disagrees with its own p-value of 0.743675, which is greater than 0.05.",
    "Result: the independent T-test was performed for Glucose, Blood Pressure, and BMI. All p-values are greater than 0.05, indicating no statistically significant difference between the two files.",
]
OUTPUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
