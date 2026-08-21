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

"""Experiment 3D: compare univariate and regression results between datasets."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from scipy.stats import kurtosis, skew


OUTPUT = BASE / "3D_Comparison" / "output" / "experiment_3d_output.txt"
RESULTS = BASE / "3D_Comparison" / "results"
RESULTS.mkdir(parents=True, exist_ok=True)
rows = []

for dataset, filename in [("UCI-compatible diabetes", "uci_diabetes.csv"), ("Pima Indians", "pima_indians_diabetes.csv")]:
    frame = load_dataset(filename)
    for feature in FEATURES:
        values = frame[feature].dropna()
        rows.extend([
            {"dataset": dataset, "category": "univariate", "measure": "mean", "feature": feature, "value": values.mean()},
            {"dataset": dataset, "category": "univariate", "measure": "median", "feature": feature, "value": values.median()},
            {"dataset": dataset, "category": "univariate", "measure": "variance", "feature": feature, "value": values.var(ddof=1)},
            {"dataset": dataset, "category": "univariate", "measure": "standard_deviation", "feature": feature, "value": values.std(ddof=1)},
            {"dataset": dataset, "category": "univariate", "measure": "skewness", "feature": feature, "value": skew(values, bias=False)},
            {"dataset": dataset, "category": "univariate", "measure": "kurtosis", "feature": feature, "value": kurtosis(values, fisher=True, bias=False)},
        ])

regression_files = {
    "bivariate": BASE / "3B_Bivariate_Regression" / "results" / "regression_results.csv",
    "multiple": BASE / "3C_Multiple_Regression" / "results" / "multiple_regression_results.csv",
}
for _, path in regression_files.items():
        regression = pd.read_csv(path)
        if "analysis" in regression.columns:
            for _, row in regression.iterrows():
                metric = "linear_regression_r2" if row["analysis"] == "linear_regression_glucose_to_bmi" else "logistic_regression_accuracy"
                rows.append({"dataset": row["dataset"], "category": "regression", "measure": metric, "feature": "", "value": row["value"]})
multiple = pd.read_csv(regression_files["multiple"])
for _, row in multiple.iterrows():
    rows.append({"dataset": row["dataset"], "category": "regression", "measure": "multiple_regression_r2", "feature": "BMI", "value": row["r2"]})

comparison = pd.DataFrame(rows)
comparison.to_csv(RESULTS / "comparison_table.csv", index=False)
univariate_plot = comparison[comparison["category"] == "univariate"].query("measure in ['mean', 'median', 'standard_deviation']")
g = sns.catplot(data=univariate_plot, x="feature", y="value", hue="dataset", col="measure", kind="bar", col_wrap=1, height=4, aspect=2.2)
g.set_xticklabels(rotation=35, ha="right")
g.fig.tight_layout()
g.savefig(RESULTS / "univariate_comparison.png", dpi=160)
plt.close("all")

reg_plot = comparison[comparison["category"] == "regression"].copy()
plt.figure(figsize=(10, 5))
sns.barplot(data=reg_plot, x="measure", y="value", hue="dataset")
plt.xticks(rotation=25, ha="right")
plt.ylim(0, 1)
plt.title("Regression metric comparison")
plt.tight_layout()
plt.savefig(RESULTS / "regression_comparison.png", dpi=160)
plt.close()

lines = [
    "EXPERIMENT 3D - COMPARISON OF UCI-COMPATIBLE AND PIMA RESULTS",
    comparison.to_string(index=False),
    "",
    "Generated: comparison_table.csv, univariate_comparison.png, regression_comparison.png",
    "Interpretation: the two files are two public Pima-schema source mirrors; they should not be interpreted as independent populations. Differences, if present, reflect source-file/version handling.",
    "Result: the requested univariate, bivariate, and multiple-regression comparison was generated from executed results.",
]
OUTPUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
