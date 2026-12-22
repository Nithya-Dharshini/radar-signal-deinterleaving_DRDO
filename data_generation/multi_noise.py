import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def add_noise(pulse_time, noise_type):
    """ Add different types of noise to the pulse time """
    if noise_type == "gaussian":
        return pulse_time + np.random.normal(0, 0.05)  # Mean 0, Std Dev 0.05
    elif noise_type == "uniform":
        return pulse_time + np.random.uniform(-0.1, 0.1)
    elif noise_type == "impulse":
        return pulse_time + np.random.choice([0, np.random.uniform(-0.5, 0.5)], p=[0.9, 0.1])
    elif noise_type == "phase":
        return pulse_time * np.exp(1j * np.random.normal(0, 0.1))
    elif noise_type == "multiplicative":
        return pulse_time * (1 + np.random.normal(0, 0.05))
    else:
        return pulse_time  # No noise

def radar_interleaving_to_csv(tasks, duration, output_file, noise_types):
    """
    Generate interleaved radar pulse data with different noise types and save to a single CSV file.
    """
    schedule = []

    for noise_type in noise_types:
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
                noisy_pulse_time = add_noise(pulse_time, noise_type)
                schedule.append({
                    "Time (ms)": noisy_pulse_time.real,  # Handle complex values from phase noise
                    "Train ID": train_id,
                    "Frequency (Hz)": freq,
                    "Pulse Width (ms)": pw,
                    "Amplitude": amp,
                    "Time of Arrival (ms)": toa,
                    "Pulse Repetition Interval (ms)": pri,
                    "Angle of Arrival (°)": aoa,
                    "Noise Type": noise_type
                })

    df = pd.DataFrame(schedule)
    df.sort_values(by="Time (ms)", inplace=True)
    df.to_csv(output_file, index=False)
    print(f"CSV file saved as {output_file}.")

# Example Configuration
num_signals = 40  # Number of radar trains
duration = 5000  # Total duration (ms)

# Generate tasks with random parameters for demonstration
tasks = [
    {
        "train_id": f"Train_{i+1}",
        "freq": np.random.uniform(1e9, 10e9),
        "pw": np.random.uniform(0.1, 0.5),  # Pulse width (ms)
        "amp": np.random.uniform(1, 10),
        "toa": np.random.randint(0, 50),
        "pri": np.random.uniform(0.001, 15),  # PRI between 1 ns and 15 ms
        "aoa": np.random.uniform(0, 180)
    }
    for i in range(num_signals)
]

# Single CSV for all noise types
output_csv = "data/radar_pulse_schedule_all_noise.csv"
noise_types = ["gaussian", "uniform", "impulse", "phase", "multiplicative"]
radar_interleaving_to_csv(tasks, duration, output_csv, noise_types)
