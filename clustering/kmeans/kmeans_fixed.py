import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
import shap

def radar_interleaving_to_csv(tasks, duration, output_file):
    """
    Generate interleaved radar pulse data and save to a CSV file.

    Parameters:
    tasks (list): List of dictionaries with radar task configurations.
    duration (int): Total duration for generating the radar pulses (ms).
    output_file (str): File path to save the CSV file.
    """
    schedule = []

    for task in tasks:
        train_id = task["train_id"]
        freq = task["freq"]
        pw = task["pw"]
        amp = task["amp"]
        toa = task["toa"]
        pri = task["pri"]
        aoa = task["aoa"]

        if pw >= pri:
            print(f"Pulse width ({pw} ms) must be less than PRI ({pri} ms). Skipping {train_id}.")
            continue

        pulse_times = np.arange(toa, duration, pri)

        for pulse_time in pulse_times:
            noisy_pulse_time = pulse_time + np.random.uniform(-0.1, 0.1)  # Add noise
            schedule.append({
                "Time (ms)": noisy_pulse_time,
                "Train ID": train_id,
                "Frequency (Hz)": freq,
                "Pulse Width (ms)": pw,
                "Amplitude": amp,
                "Time of Arrival (ms)": toa,
                "Pulse Repetition Interval (ms)": pri,
                "Angle of Arrival (°)": aoa
            })

    df = pd.DataFrame(schedule)
    df.sort_values(by="Time (ms)", inplace=True)
    df.to_csv(output_file, index=False)
    print(f"CSV file saved as {output_file}.")

# Example Configuration
num_signals = 30  # Number of radar trains
duration = 1000  # Total duration (ms)

# Generate tasks with random parameters for demonstration
tasks = [
    {
        "train_id": f"Train_{i+1}",
        "freq": np.random.uniform(1e9, 10e9),
        "pw": np.random.uniform(0.1, 0.5),  # Pulse width (ns to ms)
        "amp": np.random.uniform(1, 10),
        "toa": np.random.randint(0, 50),
        "pri": np.random.uniform(0.001, 15),  # PRI between 1 ns and 15 ms
        "aoa": np.random.uniform(0, 180)
    }
    for i in range(num_signals)
]

# Call the function to generate the CSV
output_csv = "data/radar_pulse_schedule_with_noise.csv"
radar_interleaving_to_csv(tasks, duration, output_csv)

# Load the generated CSV file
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
    colors = plt.cm.tab10

    # Plot each train's pulses
    for i, train_id in enumerate(train_ids):
        train_data = data[data["Train ID"] == train_id]
        plt.scatter(train_data["Time (ms)"], [train_id] * len(train_data),
                    color=colors(i / len(train_ids)), label=train_id, s=30)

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

# Apply clustering to radar pulse data
def apply_clustering(data, n_clusters=3):
    """
    Apply K-Means clustering to the radar pulse data and calculate validation metrics.

    Parameters:
    data (DataFrame): Radar pulse schedule.
    n_clusters (int): Number of clusters.

    Returns:
    DataFrame: Data with cluster labels.
    """
    features = data[["Time (ms)", "Amplitude"]]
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
    plt.scatter(data["Time (ms)"], data["Amplitude"], c=data["Cluster"], cmap="tab10", s=30)
    plt.title("Clustering of Radar Pulses", fontsize=16)
    plt.xlabel("Time (ms)", fontsize=14)
    plt.ylabel("Amplitude", fontsize=14)
    plt.colorbar(label="Cluster")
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
    kmeans = KMeans(n_clusters=3, random_state=42).fit(features)
    explainer = shap.Explainer(kmeans.predict, features)
    shap_values = explainer(features)

    shap.summary_plot(shap_values, features, plot_type="bar")
    shap.summary_plot(shap_values, features)

# Run interleaving check
if check_interleaving(data):
    print("The radar pulses are correctly interleaved.")
else:
    print("The radar pulses are NOT interleaved correctly. Check the CSV file.")

# Visualize signals
visualize_signals(data)
visualize_interleaved_signals(data)

# Apply clustering and visualize
clustered_data = apply_clustering(data)

# Explain clustering with XAI
features = data[["Time (ms)", "Amplitude"]]
explain_clustering(clustered_data, features)
