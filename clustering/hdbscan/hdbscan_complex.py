import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from hdbscan import HDBSCAN
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score

# Define dataset paths
dataset_paths = {
    "Random Interleaved": "data/random_interleaved.csv",
    "Equal Interleaved": "data/equal_interleaved.csv",
    "Pattern Interleaved": "data/pattern_interleaved.csv"
}

# Process each dataset
for name, path in dataset_paths.items():
    # Load dataset
    data = pd.read_csv(path)
    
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
    
    if len(set(labels)) > 1:  # At least 2 clusters required for meaningful evaluation
        silhouette = silhouette_score(features_scaled, labels)
        davies_bouldin = davies_bouldin_score(features_scaled, labels)
        calinski_harabasz = calinski_harabasz_score(features_scaled, labels)
        
        print(f"--- {name} ---")
        print(f"Silhouette Score: {silhouette:.4f}")
        print(f"Davies-Bouldin Score: {davies_bouldin:.4f}")
        print(f"Calinski-Harabasz Index: {calinski_harabasz:.4f}")
    else:
        print(f"--- {name} ---")
        print("Not enough clusters for evaluation metrics.")

    # Visualize clusters
    plt.figure(figsize=(14, 6))
    plt.scatter(data["Time (ms)"], data["Frequency (Hz)"], c=data["Cluster"], cmap="viridis", s=30, alpha=0.7)
    plt.title(f"HDBSCAN Clustering of Radar Pulses ({name})", fontsize=16)
    plt.xlabel("Time (ms)", fontsize=14)
    plt.ylabel("Frequency (Hz)", fontsize=14)
    plt.colorbar(label="Cluster ID")
    plt.grid(alpha=0.5)
    plt.show()
    
    # Save clustered data
    output_path = f"results/clustered_{name.lower().replace(' ', '_')}.csv"
    data.to_csv(output_path, index=False)
    print(f"Clustered data saved to {output_path}.")
