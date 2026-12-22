from sklearn.cluster import KMeans, MiniBatchKMeans, DBSCAN
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from scipy.stats import mode
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Load the fixed dataset
dataset_path = "data/final_freezed_dataset.csv"
data = pd.read_csv(dataset_path)

# Select features for clustering
features = data[["Time (ms)", "Frequency (Hz)", "Pulse Width (ms)", "Amplitude", "Angle of Arrival (°)"]]

# Standardize the features
scaler = StandardScaler()
features_scaled = scaler.fit_transform(features)

# Apply KMeans
kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
kmeans_labels = kmeans.fit_predict(features_scaled)

# Apply MiniBatchKMeans (memory-efficient alternative to Agglomerative Clustering)
minibatch_kmeans = MiniBatchKMeans(n_clusters=5, random_state=42, batch_size=1000)
minibatch_labels = minibatch_kmeans.fit_predict(features_scaled)

# Apply DBSCAN
dbscan = DBSCAN(eps=0.5, min_samples=5)
dbscan_labels = dbscan.fit_predict(features_scaled)

# Combine the clustering results using majority voting
labels_matrix = np.array([kmeans_labels, minibatch_labels, dbscan_labels])
ensemble_labels = mode(labels_matrix, axis=0)[0].flatten()

data["Cluster"] = ensemble_labels

# Evaluation Metrics
if len(set(ensemble_labels)) > 1:
    silhouette = silhouette_score(features_scaled, ensemble_labels)
    davies_bouldin = davies_bouldin_score(features_scaled, ensemble_labels)
    calinski_harabasz = calinski_harabasz_score(features_scaled, ensemble_labels)
    
    print(f"Silhouette Score: {silhouette:.4f}")
    print(f"Davies-Bouldin Score: {davies_bouldin:.4f}")
    print(f"Calinski-Harabasz Index: {calinski_harabasz:.4f}")
else:
    print("Not enough clusters for evaluation metrics.")

# Visualize clusters
plt.figure(figsize=(14, 6))
plt.scatter(data["Time (ms)"], data["Frequency (Hz)"], c=data["Cluster"], cmap="viridis", s=30, alpha=0.7)
plt.title("Ensemble Clustering of Radar Pulses", fontsize=16)
plt.xlabel("Time (ms)", fontsize=14)
plt.ylabel("Frequency (Hz)", fontsize=14)
plt.colorbar(label="Cluster ID")
plt.grid(alpha=0.5)
plt.show()

# Save clustered data
output_path = "results/ensemble.csv"
data.to_csv(output_path, index=False)
print(f"Clustered data saved to {output_path}.")
