"""
Experiment 4: Classification using K-Nearest Neighbors and Decision Tree
------------------------------------------------------------------------
Objective: Classify flower species based on petal/sepal measurements
using KNN and Decision Tree classifiers; compare accuracy and plot the
confusion matrix.

Author: Abijith U
Reg No : 24CS0021
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

INPUT_FILE = os.path.join("..", "input_output", "iris_like_data.csv")
OUTPUT_DIR = os.path.join("..", "input_output")
OUTPUT_TXT = os.path.join(OUTPUT_DIR, "exp4_output.txt")


def main():
    results = []

    df = pd.read_csv(INPUT_FILE)
    results.append("===== Dataset Preview =====")
    results.append(str(df.head()))
    results.append(f"\nClass distribution:\n{df['Species'].value_counts()}")

    X = df[["PetalLength", "PetalWidth", "SepalLength", "SepalWidth"]]
    le = LabelEncoder()
    y = le.fit_transform(df["Species"])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # --- KNN Classifier ---
    knn = KNeighborsClassifier(n_neighbors=3)
    knn.fit(X_train_scaled, y_train)
    knn_pred = knn.predict(X_test_scaled)
    knn_acc = accuracy_score(y_test, knn_pred)

    results.append("\n===== K-Nearest Neighbors (k=3) =====")
    results.append(f"Accuracy: {knn_acc:.4f}")
    results.append("Classification Report:\n" + classification_report(y_test, knn_pred, target_names=le.classes_))

    # --- Decision Tree Classifier ---
    dt = DecisionTreeClassifier(max_depth=3, random_state=42)
    dt.fit(X_train, y_train)
    dt_pred = dt.predict(X_test)
    dt_acc = accuracy_score(y_test, dt_pred)

    results.append("\n===== Decision Tree (max_depth=3) =====")
    results.append(f"Accuracy: {dt_acc:.4f}")
    results.append("Classification Report:\n" + classification_report(y_test, dt_pred, target_names=le.classes_))

    results.append("\n===== Model Comparison =====")
    results.append(f"KNN Accuracy           : {knn_acc:.4f}")
    results.append(f"Decision Tree Accuracy : {dt_acc:.4f}")

    # Confusion matrix plots
    for name, preds in [("knn", knn_pred), ("decision_tree", dt_pred)]:
        cm = confusion_matrix(y_test, preds)
        plt.figure(figsize=(5, 4))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=le.classes_, yticklabels=le.classes_)
        plt.xlabel("Predicted")
        plt.ylabel("Actual")
        plt.title(f"Confusion Matrix - {name.upper()}")
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, f"confusion_matrix_{name}.png"))
        plt.close()

    # Predict a new sample
    new_sample = pd.DataFrame({"PetalLength": [4.8], "PetalWidth": [1.6],
                                "SepalLength": [6.2], "SepalWidth": [2.9]})
    new_scaled = scaler.transform(new_sample)
    pred_class = le.inverse_transform(knn.predict(new_scaled))[0]
    results.append(f"\nKNN Prediction for new sample {new_sample.iloc[0].to_dict()}: {pred_class}")

    output_text = "\n".join(results)
    with open(OUTPUT_TXT, "w") as f:
        f.write(output_text)

    print(output_text)
    print(f"\nOutput saved to {OUTPUT_TXT}")


if __name__ == "__main__":
    main()
