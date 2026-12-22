import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from hdbscan import HDBSCAN
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score

# Load the fixed dataset
dataset_path = "data/radar_pulse_schedule_with_gaussian_noise10signals.csv"
data = pd.read_csv(dataset_path)

# Select features for clustering
features = data[["Time (ms)", "Frequency (Hz)", "Pulse Width (ms)", "Amplitude", "Angle of Arrival (°)"]]

# Standardize the features
scaler = StandardScaler()
features_scaled = scaler.fit_transform(features)

# Apply HDBSCAN
min_cluster_size = 5  # Minimum cluster size
hdbscan = HDBSCAN(min_cluster_size=min_cluster_size)
data["Cluster"] = hdbscan.fit_predict(features_scaled)

# Evaluation Metrics
labels = data["Cluster"].values

# Check if there are at least 2 clusters (Silhouette and Calinski-Harabasz require at least 2 clusters)
if len(set(labels)) > 1:
    silhouette = silhouette_score(features_scaled, labels)
    davies_bouldin = davies_bouldin_score(features_scaled, labels)
    calinski_harabasz = calinski_harabasz_score(features_scaled, labels)
    
    print(f"Silhouette Score: {silhouette:.4f}")
    print(f"Davies-Bouldin Score: {davies_bouldin:.4f}")
    print(f"Calinski-Harabasz Index: {calinski_harabasz:.4f}")
else:
    print("Not enough clusters for evaluation metrics.")

# Visualize clusters
plt.figure(figsize=(14, 6))
plt.scatter(data["Time (ms)"], data["Frequency (Hz)"], c=data["Cluster"], cmap="viridis", s=30, alpha=0.7)
plt.title("HDBSCAN Clustering of Radar Pulses", fontsize=16)
plt.xlabel("Time (ms)", fontsize=14)
plt.ylabel("Frequency (Hz)", fontsize=14)
plt.colorbar(label="Cluster ID")
plt.grid(alpha=0.5)
plt.show()

# Save clustered data
output_path = "results/hdbscan_tuned.csv"
data.to_csv(output_path, index=False)
print(f"Clustered data saved to {output_path}.")
