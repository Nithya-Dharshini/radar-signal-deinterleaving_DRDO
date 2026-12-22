# Real-Time Signal Deinterleaving Using Clustering

Separates interleaved radar pulse trains by emitter using unsupervised clustering on synthetic data.

## Methods
K-Means, GMM, DBSCAN, HDBSCAN, OPTICS and an ensemble, evaluated with Silhouette, Davies-Bouldin and Calinski-Harabasz scores.

## Layout
- `data_generation/` synthetic pulse generators
- `clustering/` one folder per method
- `visualization/` plots
- `data/` input datasets
- `results/` script outputs (not committed)
- `docs/` project report

## Run
Run from the repository root:

    pip install -r requirements.txt
    python clustering/dbscan/dbscan_equal.py

Large datasets are not committed. These generators write them into `data/`. Running `interleaved_patterns.py` overwrites the committed interleaved files.

- `data_generation/multi_noise.py` -> `radar_pulse_schedule_all_noise.csv`
- `data_generation/mixed_signal_types.py` -> `random_interleaved1.csv`

`hdbscan_80signals.py` and `hdbscan_tuned.py` use `data/radar_pulse_schedule_with_gaussian_noise10signals.csv`. This large file is included because no generator script for it is available here.
