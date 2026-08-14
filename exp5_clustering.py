"""
Experiment 5: Clustering using K-Means
------------------------------------------------------------------------
Objective: Segment customers into clusters based on Annual Income and
Spending Score using K-Means clustering; determine the optimal number of
clusters using the Elbow Method; visualize the clusters.

Author: Abijith U
Reg No : 24CS0021
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

INPUT_FILE = os.path.join("..", "input_output", "customers_data.csv")
OUTPUT_DIR = os.path.join("..", "input_output")
OUTPUT_TXT = os.path.join(OUTPUT_DIR, "exp5_output.txt")


def main():
    results = []

    df = pd.read_csv(INPUT_FILE)
    results.append("===== Dataset Preview =====")
    results.append(str(df.head()))

    X = df[["AnnualIncome_k", "SpendingScore"]]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Elbow Method to find optimal k
    inertia = []
    k_range = range(1, 8)
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        km.fit(X_scaled)
        inertia.append(km.inertia_)

    plt.figure(figsize=(7, 5))
    plt.plot(list(k_range), inertia, marker="o", color="purple")
    plt.xlabel("Number of Clusters (k)")
    plt.ylabel("Inertia")
    plt.title("Elbow Method for Optimal k")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "elbow_method.png"))
    plt.close()

    results.append("\n===== Elbow Method Inertia Values =====")
    for k, inr in zip(k_range, inertia):
        results.append(f"k={k}: inertia={inr:.2f}")

    # Fit final KMeans model with k=3 (chosen from elbow curve)
    optimal_k = 3
    kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
    df["Cluster"] = kmeans.fit_predict(X_scaled)

    sil_score = silhouette_score(X_scaled, df["Cluster"])
    results.append(f"\n===== Final Model (k={optimal_k}) =====")
    results.append(f"Silhouette Score: {sil_score:.4f}")

    results.append("\n===== Cluster Centers (original scale) =====")
    centers_original = scaler.inverse_transform(kmeans.cluster_centers_)
    centers_df = pd.DataFrame(centers_original, columns=["AnnualIncome_k", "SpendingScore"])
    results.append(str(centers_df))

    results.append("\n===== Cluster Sizes =====")
    results.append(str(df["Cluster"].value_counts().sort_index()))

    results.append("\n===== Sample of Clustered Data =====")
    results.append(str(df.head(10)))

    # Visualize clusters
    plt.figure(figsize=(8, 6))
    colors = ["#e15759", "#4e79a7", "#59a14f", "#f28e2b", "#af7aa1"]
    for cluster_id in sorted(df["Cluster"].unique()):
        cluster_data = df[df["Cluster"] == cluster_id]
        plt.scatter(cluster_data["AnnualIncome_k"], cluster_data["SpendingScore"],
                    label=f"Cluster {cluster_id}", color=colors[cluster_id % len(colors)], s=80)
    plt.scatter(centers_original[:, 0], centers_original[:, 1],
                color="black", marker="X", s=200, label="Centroids")
    plt.xlabel("Annual Income (k$)")
    plt.ylabel("Spending Score")
    plt.title(f"Customer Segments (K-Means, k={optimal_k})")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "customer_clusters.png"))
    plt.close()

    # Save clustered dataset
    clustered_path = os.path.join(OUTPUT_DIR, "customers_data_clustered.csv")
    df.to_csv(clustered_path, index=False)
    results.append(f"\nClustered dataset saved to: {clustered_path}")

    output_text = "\n".join(results)
    with open(OUTPUT_TXT, "w") as f:
        f.write(output_text)

    print(output_text)
    print(f"\nOutput saved to {OUTPUT_TXT}")


if __name__ == "__main__":
    main()
