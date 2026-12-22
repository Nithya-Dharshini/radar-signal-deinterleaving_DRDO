import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
import matplotlib.pyplot as plt

# Load the dataset
data = pd.read_csv("data/final_freezed_dataset_small.csv")

# Select features for clustering
features = data[["Time (ms)", "Frequency (Hz)", "Pulse Width (ms)", "Amplitude", "Angle of Arrival (°)"]]

# Standardize the features
scaler = StandardScaler()
features_scaled = scaler.fit_transform(features)

# Define hyperparameter grid
eps_values = np.arange(0.2, 1.0, 0.1)  # Experiment with smaller steps
min_samples_values = range(3, 10)

best_silhouette = -1
best_params = None
best_labels = None

# Grid search for hyperparameter tuning
for eps in eps_values:
    for min_samples in min_samples_values:
        dbscan = DBSCAN(eps=eps, min_samples=min_samples)
        labels = dbscan.fit_predict(features_scaled)
        num_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        
        # Proceed if at least 2 clusters are formed
        if num_clusters > 1:
            silhouette = silhouette_score(features_scaled, labels)
            davies_bouldin = davies_bouldin_score(features_scaled, labels)
            calinski_harabasz = calinski_harabasz_score(features_scaled, labels)
            
            print(f"eps: {eps}, min_samples: {min_samples}, Clusters: {num_clusters}")
            print(f"Silhouette Score: {silhouette:.4f}, Davies-Bouldin: {davies_bouldin:.4f}, Calinski-Harabasz: {calinski_harabasz:.4f}\n")
            
            # Track the best model based on Silhouette Score
            if silhouette > best_silhouette:
                best_silhouette = silhouette
                best_params = (eps, min_samples)
                best_labels = labels

# Apply the best model
if best_params:
    best_eps, best_min_samples = best_params
    print(f"\nBest Parameters -> eps: {best_eps}, min_samples: {best_min_samples}, Best Silhouette Score: {best_silhouette:.4f}")
    data["Cluster"] = best_labels
    
    # Visualize the best clustering
    plt.figure(figsize=(14, 6))
    plt.scatter(data["Time (ms)"], data["Frequency (Hz)"], c=data["Cluster"], cmap="viridis", s=30, alpha=0.7)
    plt.title("DBSCAN Clustering of Radar Pulses", fontsize=16)
    plt.xlabel("Time (ms)", fontsize=14)
    plt.ylabel("Frequency (Hz)", fontsize=14)
    plt.colorbar(label="Cluster ID")
    plt.grid(alpha=0.5)
    plt.show()
    
    # Save clustered data
    data.to_csv("results/dbscan_fixed_tuned.csv", index=False)
    print("data/Tuned clustered data saved to radar_pulse_schedule_clustered_tuned.csv")
else:
    print("No valid clustering found.")
