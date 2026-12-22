import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN
import hdbscan
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score

# Load the dataset
data_path = "data/radar_pulse_schedule_all_noise.csv"
df = pd.read_csv(data_path)

# Reduce dataset size for memory efficiency
df_sample = df.sample(n=10000, random_state=42)  # Adjust size as needed

# Selecting relevant features for clustering
features = ["Time (ms)", "Frequency (Hz)", "Pulse Width (ms)", "Amplitude", "Pulse Repetition Interval (ms)", "Angle of Arrival (°)"]
X = df_sample[features]

# Normalize the features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Reduce dimensions using PCA
pca = PCA(n_components=3)
X_pca = pca.fit_transform(X_scaled)

# Apply DBSCAN with adjusted parameters
dbscan = DBSCAN(eps=0.3, min_samples=20)
df_sample['DBSCAN_Cluster'] = dbscan.fit_predict(X_pca)

# Apply HDBSCAN (better for large datasets)
hdbscan_clusterer = hdbscan.HDBSCAN(min_cluster_size=20, min_samples=10)
df_sample['HDBSCAN_Cluster'] = hdbscan_clusterer.fit_predict(X_pca)

# Compute clustering evaluation metrics
valid_clusters = df_sample['HDBSCAN_Cluster'] != -1  # Ignore noise points
if valid_clusters.sum() > 1:
    silhouette = silhouette_score(X_pca[valid_clusters], df_sample['HDBSCAN_Cluster'][valid_clusters])
    davies_bouldin = davies_bouldin_score(X_pca[valid_clusters], df_sample['HDBSCAN_Cluster'][valid_clusters])
    calinski_harabasz = calinski_harabasz_score(X_pca[valid_clusters], df_sample['HDBSCAN_Cluster'][valid_clusters])
    print(f"Silhouette Score: {silhouette}")
    print(f"Davies-Bouldin Score: {davies_bouldin}")
    print(f"Calinski-Harabasz Index: {calinski_harabasz}")
else:
    print("Not enough clusters for evaluation.")

# Visualization of HDBSCAN results
plt.figure(figsize=(10, 6))
scatter = plt.scatter(df_sample["Time (ms)"], df_sample["Frequency (Hz)"], c=df_sample['HDBSCAN_Cluster'], cmap='tab10')
plt.title("HDBSCAN Clustering of Radar Pulses")
plt.xlabel("Time (ms)")
plt.ylabel("Frequency (Hz)")
cbar = plt.colorbar(scatter)
cbar.set_label("Cluster ID")
plt.show()

# Save results
df_sample.to_csv("results/hdbscan_noisy.csv", index=False)
print("data/Optimized clustered data saved as radar_pulse_clusters_optimized.csv")
