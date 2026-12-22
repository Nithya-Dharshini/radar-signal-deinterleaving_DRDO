import numpy as np
import pandas as pd

# Parameter Ranges
num_signals = 15
pri_range = (1e-6, 15e-3)
frequency_range = (1e9, 18e9)
pw_range = (100e-9, 500e-9)
amplitude_range = (0, -65)
aoa_range = (0, 360)
num_levels_range = (2, 16)
pulses_per_train = 10

def calculate_gaussian_params(num_signals, duration):
    mean = 0
    c1 = 0.002
    std_dev = (c1 * duration) / num_signals
    return mean, np.clip(std_dev, 0.01, 0.5)

def radar_interleaving_to_csv(tasks, duration, output_file, mean, std_dev):
    schedule = []
    for task in tasks:
        if task["pw"] >= task["pri"]:
            continue
        pulse_times = np.arange(task["toa"], duration, task["pri"])
        for pulse_time in pulse_times[:1000]:  # Limit number of pulses to avoid memory overflow
            noisy_pulse_time = max(0, pulse_time + np.random.normal(mean, std_dev))  # Ensure no negative values
            schedule.append({
                "Time (ms)": noisy_pulse_time,
                "Train ID": task["train_id"],
                "Frequency (Hz)": task["freq"],
                "Pulse Width (ms)": task["pw"],
                "Amplitude": task["amp"],
                "Time of Arrival (ms)": task["toa"],
                "Pulse Repetition Interval (ms)": task["pri"],
                "Angle of Arrival (°)": task["aoa"]
            })
    df = pd.DataFrame(schedule)
    df.sort_values(by="Time (ms)", inplace=True)
    df.to_csv(output_file, index=False)

def generate_fixed_signals():
    signals = []
    fixed_pri = np.random.uniform(*pri_range)
    for i in range(num_signals):
        pw = np.random.uniform(pw_range[0], min(pw_range[1], fixed_pri - 1e-9))
        signals.append({"train_id": f"Fixed_{i+1}", "toa": np.random.randint(0, 50), "pri": fixed_pri, "freq": np.random.uniform(*frequency_range), "pw": pw, "amp": np.random.uniform(*amplitude_range), "aoa": np.random.uniform(*aoa_range)})
    return signals

def generate_jitter_signals():
    signals = []
    jitter_percentage = 0.1
    for i in range(num_signals):
        base_pri = np.random.uniform(*pri_range)
        jittered_pri = base_pri + np.random.uniform(-jitter_percentage * base_pri, jitter_percentage * base_pri)
        pw = np.random.uniform(pw_range[0], min(pw_range[1], jittered_pri - 1e-9))
        signals.append({"train_id": f"Jitter_{i+1}", "toa": np.random.randint(0, 50), "pri": jittered_pri, "freq": np.random.uniform(*frequency_range), "pw": pw, "amp": np.random.uniform(*amplitude_range), "aoa": np.random.uniform(*aoa_range)})
    return signals

def generate_staggered_signals():
    signals = []
    staggered_pri_levels = np.linspace(pri_range[0], pri_range[1], np.random.randint(*num_levels_range))
    for i in range(num_signals):
        pri = np.random.choice(staggered_pri_levels)
        pw = np.random.uniform(pw_range[0], min(pw_range[1], pri - 1e-9))
        signals.append({"train_id": f"Staggered_{i+1}", "toa": np.random.randint(0, 50), "pri": pri, "freq": np.random.uniform(*frequency_range), "pw": pw, "amp": np.random.uniform(*amplitude_range), "aoa": np.random.uniform(*aoa_range)})
    return signals

def generate_switch_signals():
    signals = []
    for i in range(num_signals):
        pri = np.random.uniform(*pri_range)
        for _ in range(pulses_per_train):
            pw = np.random.uniform(pw_range[0], min(pw_range[1], pri - 1e-9))
            signals.append({"train_id": f"Switch_{i+1}", "toa": np.random.randint(0, 50), "pri": pri, "freq": np.random.uniform(*frequency_range), "pw": pw, "amp": np.random.uniform(*amplitude_range), "aoa": np.random.uniform(*aoa_range)})
    return signals

duration = 1000
tasks = generate_fixed_signals() + generate_jitter_signals() + generate_staggered_signals() + generate_switch_signals()

# Compute Gaussian noise once for consistency
mean, std_dev = calculate_gaussian_params(len(tasks), duration)

# Generate only random interleaved CSV
np.random.shuffle(tasks)
radar_interleaving_to_csv(tasks, duration, "data/random_interleaved1.csv", mean, std_dev)

print("CSV file saved as:")
print("data/- Random Interleaved: random_interleaved1.csv")
