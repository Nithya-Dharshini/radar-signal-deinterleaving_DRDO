import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
import shap
import seaborn as sns


# Load the generated CSV file
output_csv = "data/final_freezed_dataset.csv"
data = pd.read_csv(output_csv)

# Check if the schedule is interleaved
def check_interleaving(data):
    sorted_times = data["Time (ms)"].sort_values().values
    return all(sorted_times[i] <= sorted_times[i + 1] for i in range(len(sorted_times) - 1))

# Visualize radar signals
def visualize_signals(data):
    plt.figure(figsize=(14, 8))

    # Unique Train IDs
    train_ids = data["Train ID"].unique()
    colors = plt.cm.get_cmap("tab10", len(train_ids))


    # Plot each train's pulses
    for i, train_id in enumerate(train_ids):
        train_data = data[data["Train ID"] == train_id]
        plt.scatter(train_data["Time (ms)"], [train_id] * len(train_data),
                    color=colors(i), label=train_id, s=40)

    plt.title("Visualization of Radar Signals and Interleaving", fontsize=16)
    plt.xlabel("Time (ms)", fontsize=14)
    plt.ylabel("Train ID", fontsize=14)
    plt.legend(loc="upper right", fontsize=10)
    plt.grid(alpha=0.5)
    plt.tight_layout()
    plt.show()

# Visualize all signals combined
def visualize_interleaved_signals(data):
    plt.figure(figsize=(14, 6))

    plt.scatter(data["Time (ms)"], data["Amplitude"], c=data["Time (ms)"], cmap="viridis", s=30)

    plt.title("Interleaved Radar Signals", fontsize=16)
    plt.xlabel("Time (ms)", fontsize=14)
    plt.ylabel("Amplitude", fontsize=14)
    plt.colorbar(label="Time (ms)")
    plt.grid(alpha=0.5)
    plt.tight_layout()
    plt.show()

# Run interleaving check
if check_interleaving(data):
    print("The radar pulses are correctly interleaved.")
else:
    print("The radar pulses are NOT interleaved correctly. Check the CSV file.")

# Visualize signals
visualize_signals(data)
visualize_interleaved_signals(data)

# Selecting relevant features for clustering
features = data[["Frequency (Hz)", "Pulse Width (ms)", "Amplitude", "Pulse Repetition Interval (ms)"]]

bic_scores = []
aic_scores = []
possible_components = range(2, 15)  # Adjust the range as needed

for n in possible_components:
    gmm = GaussianMixture(n_components=n, random_state=42)
    gmm.fit(features)
    bic_scores.append(gmm.bic(features))
    aic_scores.append(gmm.aic(features))

# Find the optimal number of components
optimal_components = possible_components[np.argmin(bic_scores)]
print(f"Optimal number of components (GMM) based on BIC: {optimal_components}")

# Fit GMM with the optimal number
gmm = GaussianMixture(n_components=optimal_components, random_state=42)
data["GMM_Cluster"] = gmm.fit_predict(features)


# Evaluate clustering
silhouette_gmm = silhouette_score(features, data["GMM_Cluster"])
davies_bouldin_gmm = davies_bouldin_score(features, data["GMM_Cluster"])
calinski_harabasz_gmm = calinski_harabasz_score(features, data["GMM_Cluster"])

# Print evaluation scores
print("GMM Clustering Evaluation:")
print(f"Silhouette Score: {silhouette_gmm}")
print(f"Davies-Bouldin Score: {davies_bouldin_gmm}")
print(f"Calinski-Harabasz Index: {calinski_harabasz_gmm}")

# Visualize GMM Clusters
plt.figure(figsize=(10, 6))
sns.scatterplot(x=data["Frequency (Hz)"], y=data["Amplitude"], hue=data["GMM_Cluster"], palette="coolwarm")
plt.title("GMM Clustering")
plt.xlabel("Frequency (Hz)")
plt.ylabel("Amplitude")
plt.legend(title="Cluster")
plt.show()

# Apply SHAP for Explainable AI
explainer = shap.Explainer(gmm.predict, features)
shap_values = explainer(features)

# Summary plot
shap.summary_plot(shap_values, features)

