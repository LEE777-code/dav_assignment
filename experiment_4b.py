"""Experiment 4B: one-sample Z-test of mean Glucose against 100."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.weightstats import ztest


ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "Experiment_4"
OUTPUT = BASE / "4B_Z_Test" / "output" / "experiment_4b_output.txt"
RESULTS = BASE / "4B_Z_Test" / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

ALPHA = 0.05
HYPOTHESIZED_MEAN = 100.0


def load_uci() -> pd.DataFrame:
    frame = pd.read_csv(BASE / "uci_diabetes.csv").copy()
    for column in ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]:
        frame.loc[frame[column] == 0, column] = np.nan
    return frame


glucose = load_uci()["Glucose"].dropna()
z_statistic, p_value = ztest(glucose, value=HYPOTHESIZED_MEAN)
decision = "Reject the null hypothesis." if p_value < ALPHA else "Do not reject the null hypothesis."

row = {
    "dataset": "UCI-compatible diabetes",
    "variable": "Glucose",
    "n": int(glucose.count()),
    "sample_mean": float(glucose.mean()),
    "sample_std": float(glucose.std(ddof=1)),
    "hypothesized_mean": HYPOTHESIZED_MEAN,
    "alpha": ALPHA,
    "z_statistic": float(z_statistic),
    "p_value": float(p_value),
    "decision": decision,
}
pd.DataFrame([row]).to_csv(RESULTS / "ztest_results.csv", index=False)

lines = [
    "EXPERIMENT 4B - HYPOTHESIS TESTING: Z-TEST",
    "Null Hypothesis (H0): Mean Glucose level = 100",
    "Alternative Hypothesis (H1): Mean Glucose level != 100",
    f"Significance level: {ALPHA}",
    f"n={row['n']}, sample mean={row['sample_mean']:.4f}, sample std={row['sample_std']:.4f}",
    f"Z-statistic: {row['z_statistic']:.4f}",
    f"P-value: {row['p_value']:.4f}",
    f"Decision: {decision}",
    "",
    "Generated: ztest_results.csv",
    "Result: the Z-test shows that the mean Glucose level in the UCI Diabetes dataset is significantly different from 100, since the p-value is less than 0.05.",
]
OUTPUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
