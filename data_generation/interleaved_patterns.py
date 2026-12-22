import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Parameter ranges
num_signals = 10  # Total number of signals
frequency_range = (1e9, 10e9)  # Hz
pw_range = (0.1, 0.5)  # milliseconds
amplitude_range = (1, 10)  # dB
toa_range = (0, 50)  # milliseconds
pri_range = (0.001, 15)  # milliseconds
aoa_range = (0, 180)  # degrees

def calculate_gaussian_params(num_tasks, duration):
    mean = duration / (2 * num_tasks)
    std_dev = mean / 3
    return mean, std_dev

# Generate pulse signals with the condition PW < PRI
def generate_pulse_signal():
    pri = np.random.uniform(*pri_range)
    pw = np.random.uniform(*pw_range)
    while pw >= pri:  # Ensure PW < PRI
        pw = np.random.uniform(*pw_range)
    
    return {
        "PRI": pri,
        "Frequency": np.random.uniform(*frequency_range),
        "PW": pw,
        "Amplitude": np.random.uniform(*amplitude_range),
    }

# Generate signals of different types
def generate_signals(signal_type):
    signals = []
    while len(signals) < num_signals:
        signal = generate_pulse_signal()
        if signal:  # Only add valid signals
            if signal_type == "staggered":
                signal["PRI"] = np.random.choice([pri_range[0] * 1.5, pri_range[1] / 2])
            elif signal_type == "jitter":
                signal["PRI"] += np.random.uniform(-0.1 * signal["PRI"], 0.1 * signal["PRI"])
            elif signal_type == "switch":
                signal["PRI"] = np.random.uniform(pri_range[0] * 2, pri_range[1] / 3)  # Custom PRI variation for switch signals
            signal["Train ID"] = f"{signal_type}_Train_{len(signals) + 1}"
            signal["Time of Arrival (ms)"] = np.random.randint(*toa_range)
            signal["Angle of Arrival (°)"] = np.random.uniform(*aoa_range)
            signals.append(signal)
    return signals

def radar_interleaving_to_csv(tasks, duration, output_file):
    schedule = []
    mean, std_dev = calculate_gaussian_params(len(tasks), duration)
    print(f"Using Gaussian noise: Mean={mean}, Std Dev={std_dev}")

    for task in tasks:
        train_id = task["Train ID"]
        freq = task["Frequency"]
        pw = task["PW"]
        amp = task["Amplitude"]
        toa = task["Time of Arrival (ms)"]
        pri = task["PRI"]
        aoa = task["Angle of Arrival (°)"]

        if pw >= pri:
            print(f"Pulse width ({pw} ms) must be less than PRI ({pri} ms). Skipping {train_id}.")
            continue

        pulse_times = np.arange(toa, duration, pri)

        for pulse_time in pulse_times:
            noisy_pulse_time = pulse_time + np.random.normal(mean, std_dev)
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

# Generate signals
fixed_signals = generate_signals("Fixed")
switch_signals = generate_signals("Switch")
staggered_signals = generate_signals("Staggered")
jitter_signals = generate_signals("Jitter")

# SCENARIO 1: FIXED PATTERN INTERLEAVING (Fixed → Switch → Staggered → Jitter → Repeat)
pattern_interleaved = []
for i in range(min(len(fixed_signals), len(switch_signals), len(staggered_signals), len(jitter_signals))):
    pattern_interleaved.extend([fixed_signals[i], switch_signals[i], staggered_signals[i], jitter_signals[i]])
radar_interleaving_to_csv(pattern_interleaved, duration=1000, output_file="data/pattern_interleaved.csv")

# SCENARIO 2: RANDOMIZED INTERLEAVING
random_signals = fixed_signals + switch_signals + staggered_signals + jitter_signals
np.random.shuffle(random_signals)
radar_interleaving_to_csv(random_signals, duration=1000, output_file="data/random_interleaved.csv")

# SCENARIO 3: EQUAL DISTRIBUTION INTERLEAVING
equal_interleaved = []
for i in range(len(fixed_signals)):
    equal_interleaved.append(fixed_signals[i])
    if i < len(switch_signals): equal_interleaved.append(switch_signals[i])
    if i < len(staggered_signals): equal_interleaved.append(staggered_signals[i])
    if i < len(jitter_signals): equal_interleaved.append(jitter_signals[i])
radar_interleaving_to_csv(equal_interleaved, duration=1000, output_file="data/equal_interleaved.csv")

print("Generated interleaved signal files:")
print("data/- Pattern Interleaved: pattern_interleaved.csv")
print("data/- Random Interleaved: random_interleaved.csv")
print("data/- Equal Distribution Interleaved: equal_interleaved.csv")
