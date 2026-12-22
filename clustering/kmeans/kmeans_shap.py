import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
import shap

# Load the generated CSV file
output_csv = "data/final_freezed_dataset.csv"
data = pd.read_csv(output_csv)

# Check if the schedule is interleaved
def check_interleaving(data):
    sorted_times = data["Time (ms)"].sort_values().values
    return all(sorted_times[i] <= sorted_times[i + 1] for i in range(len(sorted_times) - 1))

# Visualize radar pulse trains
def visualize_trains(data):
    plt.figure(figsize=(14, 8))

    # Unique Train IDs
    train_ids = data["Train ID"].unique()
    colors = plt.cm.get_cmap("tab10", len(train_ids))  # Dynamically adjust colors

    # Plot each train's pulses
    for i, train_id in enumerate(train_ids):
        train_data = data[data["Train ID"] == train_id]
        plt.scatter(train_data["Time (ms)"], [train_id] * len(train_data),
                    color=colors(i / len(train_ids)), label=train_id, s=30)

    plt.title("Visualization of Radar Pulse Trains and Interleaving", fontsize=16)
    plt.xlabel("Time (ms)", fontsize=14)
    plt.ylabel("Train ID", fontsize=14)
    plt.legend(loc="upper right", fontsize=10)
    plt.grid(alpha=0.5)
    plt.tight_layout()
    plt.show()

# Visualize all pulse trains combined
def visualize_interleaved_trains(data):
    plt.figure(figsize=(14, 6))

    plt.scatter(data["Time (ms)"], data["Amplitude"], c=data["Time (ms)"], cmap="viridis", s=30)

    plt.title("Interleaved Radar Pulse Trains", fontsize=16)
    plt.xlabel("Time (ms)", fontsize=14)
    plt.ylabel("Amplitude", fontsize=14)
    plt.colorbar(label="Time (ms)")
    plt.grid(alpha=0.5)
    plt.tight_layout()
    plt.show()

# Apply clustering to radar pulse data
def apply_clustering(data, n_clusters=None):
    """
    Apply K-Means clustering to the radar pulse data with selected features 
    and calculate validation metrics.

    Parameters:
    data (DataFrame): Radar pulse schedule.
    n_clusters (int): Number of clusters (default: number of trains).

    Returns:
    DataFrame: Data with cluster labels.
    """
    if n_clusters is None:
        n_clusters = len(data["Train ID"].unique())

    # Selecting features (excluding "Time (ms)" and "Amplitude")
    selected_features = ["Pulse Width (ms)", "Pulse Repetition Interval (ms)"]
    if "Frequency (GHz)" in data.columns:
        selected_features.append("Frequency (GHz)")

    features = data[selected_features]

    # Apply K-Means clustering
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    data["Cluster"] = kmeans.fit_predict(features)

    # Calculate validation metrics
    silhouette_avg = silhouette_score(features, data["Cluster"])
    davies_bouldin = davies_bouldin_score(features, data["Cluster"])
    calinski_harabasz = calinski_harabasz_score(features, data["Cluster"])

    print(f"Silhouette Score: {silhouette_avg:.4f}")
    print(f"Davies-Bouldin Score: {davies_bouldin:.4f}")
    print(f"Calinski-Harabasz Index: {calinski_harabasz:.4f}")

    # Visualize clusters
    plt.figure(figsize=(14, 6))
    colors = plt.cm.get_cmap("tab10", n_clusters)
    for cluster in range(n_clusters):
        cluster_data = data[data["Cluster"] == cluster]
        plt.scatter(cluster_data["Pulse Width (ms)"], cluster_data["Pulse Repetition Interval (ms)"],
                    color=colors(cluster / n_clusters), label=f"Cluster {cluster}", s=30)

    plt.title("Clustering of Radar Pulse Trains", fontsize=16)
    plt.xlabel("Pulse Width (ms)", fontsize=14)
    plt.ylabel("Pulse Repetition Interval (ms)", fontsize=14)
    plt.legend(loc="upper right", fontsize=10)
    plt.grid(alpha=0.5)
    plt.tight_layout()
    plt.show()

    return data


# Apply Explainable AI (XAI)
def explain_clustering(data, features):
    """
    Use SHAP to explain the clustering decisions.

    Parameters:
    data (DataFrame): Radar pulse schedule with cluster labels.
    features (DataFrame): Features used for clustering.
    """
    kmeans = KMeans(n_clusters=len(data["Train ID"].unique()), random_state=42).fit(features)
    explainer = shap.Explainer(kmeans.predict, features)
    shap_values = explainer(features)

    shap.summary_plot(shap_values, features, plot_type="bar")
    shap.summary_plot(shap_values, features)


# Run interleaving check
if check_interleaving(data):
    print("The radar pulses are correctly interleaved.")
else:
    print("The radar pulses are NOT interleaved correctly. Check the CSV file.")

# Visualize trains
visualize_trains(data)
visualize_interleaved_trains(data)

# Apply clustering and visualize
clustered_data = apply_clustering(data)

# Explain clustering with XAI
features = data[["Pulse Width (ms)", "Pulse Repetition Interval (ms)"]]
explain_clustering(clustered_data, features)
