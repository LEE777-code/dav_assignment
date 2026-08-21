"""Experiment 4A: normal curves for Glucose and BMI in the UCI diabetes dataset."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import norm, skew


ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "Experiment_4"
OUTPUT = BASE / "4A_Normal_Curves" / "output" / "experiment_4a_output.txt"
RESULTS = BASE / "4A_Normal_Curves" / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

FEATURES = ["Glucose", "BMI"]


def load_uci() -> pd.DataFrame:
    frame = pd.read_csv(BASE / "uci_diabetes.csv").copy()
    for column in ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]:
        frame.loc[frame[column] == 0, column] = np.nan
    return frame


sns.set_theme(style="whitegrid")
frame = load_uci()
rows = []
lines = ["EXPERIMENT 4A - DATA VISUALIZATION: NORMAL CURVES"]

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for ax, feature in zip(axes, FEATURES):
    values = frame[feature].dropna()
    mean = float(values.mean())
    std = float(values.std(ddof=1))
    feature_skew = float(skew(values, bias=False))
    rows.append(
        {
            "dataset": "UCI-compatible diabetes",
            "feature": feature,
            "n": int(values.count()),
            "mean": mean,
            "standard_deviation": std,
            "skewness": feature_skew,
        }
    )
    sns.histplot(values, bins=25, kde=True, stat="density", color="#93c5fd", edgecolor="white", ax=ax)
    x = np.linspace(values.min(), values.max(), 400)
    ax.plot(x, norm.pdf(x, mean, std), color="#dc2626", linewidth=2, label="Normal curve")
    ax.axvline(mean, color="#111827", linestyle="--", linewidth=1, label=f"Mean={mean:.2f}")
    ax.set_title(f"{feature}: histogram, KDE, and normal curve")
    ax.set_xlabel(feature)
    ax.set_ylabel("Density")
    ax.legend()
    lines.append(
        f"{feature}: n={int(values.count())}, mean={mean:.4f}, std={std:.4f}, skewness={feature_skew:.4f}"
    )

fig.suptitle("UCI Diabetes: Glucose and BMI distributions")
fig.tight_layout()
fig.savefig(RESULTS / "normal_curves_glucose_bmi.png", dpi=160)
plt.close(fig)

for feature in FEATURES:
    values = frame[feature].dropna()
    mean = float(values.mean())
    std = float(values.std(ddof=1))
    plt.figure(figsize=(8, 5))
    sns.histplot(values, bins=25, kde=True, stat="density", color="#93c5fd", edgecolor="white")
    x = np.linspace(values.min(), values.max(), 400)
    plt.plot(x, norm.pdf(x, mean, std), color="#dc2626", linewidth=2, label="Normal curve")
    plt.axvline(mean, color="#111827", linestyle="--", linewidth=1, label=f"Mean={mean:.2f}")
    plt.title(f"UCI Diabetes {feature} with KDE and normal curve")
    plt.xlabel(feature)
    plt.ylabel("Density")
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTS / f"normal_curve_{feature.lower()}.png", dpi=160)
    plt.close()

pd.DataFrame(rows).to_csv(RESULTS / "distribution_parameters.csv", index=False)
lines += [
    "",
    "Generated: distribution_parameters.csv, normal_curves_glucose_bmi.png, normal_curve_glucose.png, normal_curve_bmi.png",
    "Interpretation: both attributes are unimodal. Glucose and BMI are mildly right-skewed relative to the superimposed normal curves, so the empirical KDE is slightly heavier on the right than a perfect bell curve.",
    "Result: histograms with KDE curves and superimposed SciPy normal curves were generated for Glucose and BMI from the UCI Diabetes dataset.",
]
OUTPUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
