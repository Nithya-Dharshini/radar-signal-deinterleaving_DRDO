import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import OPTICS
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score

# Load the dataset (Modify the file path as needed)
data = pd.read_csv("data/final_freezed_dataset_small.csv")

# Select relevant features (Ensure these column names exist in your dataset)
X = data[['Time (ms)', 'Amplitude']]

# Drop missing values if any
X = X.dropna()

# Convert X to NumPy array for better compatibility
X = X.to_numpy()

# Perform OPTICS clustering with adjusted parameters
optics_model = OPTICS(min_samples=5, xi=0.1, min_cluster_size=0.05)
optics_model.fit(X)

# Check if more than one cluster is found
if len(set(optics_model.labels_)) > 1:
    # Add the cluster labels to the original dataframe
    data['Cluster'] = optics_model.labels_

    # Compute evaluation metrics
    silhouette = silhouette_score(X, optics_model.labels_)
    db_score = davies_bouldin_score(X, optics_model.labels_)
    ch_score = calinski_harabasz_score(X, optics_model.labels_)

    # Print evaluation metrics
    print(f"Silhouette Score: {silhouette}")
    print(f"Davies-Bouldin Score: {db_score}")
    print(f"Calinski-Harabasz Index: {ch_score}")

    # Plot clustering results
    plt.figure(figsize=(14, 8))
    plt.scatter(X[:, 0], X[:, 1], c=optics_model.labels_, cmap="viridis", s=30)
    plt.title("OPTICS Clustering of Radar Signals", fontsize=16)
    plt.xlabel("Time (ms)", fontsize=14)
    plt.ylabel("Amplitude", fontsize=14)
    plt.colorbar(label="Cluster ID")
    plt.grid(alpha=0.5)
    plt.tight_layout()
    plt.show()
else:
    print("Only one cluster was found. Please adjust the OPTICS parameters to generate more clusters.")
