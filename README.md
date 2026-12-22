# Real-Time Signal Deinterleaving Using Clustering

## Table of Contents
- [Demo](#demo)
- [Overview](#overview)
- [Motivation & Goal](#motivation--goal)
- [Technical Aspect](#technical-aspect)
- [Installation](#installation)
- [Run (Linux and macOS)](#run-linux-and-macos)
- [Deployment on Heroku](#deployment-on-heroku)
- [Directory Tree](#directory-tree)
- [Bug / Feature Request](#bug--feature-request)
- [Technologies Used](#technologies-used)
- [Team](#team)
- [License](#license)
- [Credits](#credits)

## Overview
We separate interleaved radar pulses by emitter using synthetic datasets that we generated (for example, 48,153 pulses in the main fixed-signal set; the data is tabular, not images), with NumPy, pandas, scikit-learn, hdbscan and SHAP.
We compared K-Means, GMM, DBSCAN, HDBSCAN, OPTICS and ensemble clustering, and chose **GMM, DBSCAN and HDBSCAN** as the most effective: GMM handles overlapping signals, DBSCAN is robust to noise, and HDBSCAN adapts to varying densities without a preset number of clusters.

## Motivation & Goal
Radar environments contain many emitters transmitting at once, and rule-based or manual deinterleaving struggles to keep up. Our goal is to group each pulse with its source using unsupervised clustering, as a step towards real-time use. The current work runs offline.

## Technical Aspect
1. **Generate data:** simulate pulse trains, including staggered, switching and jittered PRI.
2. **Add noise:** test how clustering holds up under Gaussian and other noise.
3. **Cluster:** apply the six methods above.
4. **Tune:** adjust hyperparameters.
5. **Evaluate:** compare Silhouette, Davies-Bouldin and Calinski-Harabasz scores.
6. **Explain and visualize:** use SHAP and plots to inspect the results.

## Installation
Requires Python 3 and Git.

```bash
git clone https://github.com/YOUR-USERNAME/radar-signal-deinterleaving.git
cd radar-signal-deinterleaving
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Run (Linux and macOS)
Run scripts from the project folder:

```bash
python clustering/dbscan/dbscan_equal.py
python clustering/gmm/gmm_fixed.py
python clustering/hdbscan/hdbscan_complex.py
```

To create the large datasets that are not committed:

```bash
python data_generation/multi_noise.py
python data_generation/mixed_signal_types.py
```

`hdbscan_80signals.py` and `hdbscan_tuned.py` also need `data/radar_pulse_schedule_with_gaussian_noise10signals.csv`, which has no generator script here.

## Deployment on Heroku
Not deployed. The project is currently a set of offline scripts, so it needs a web app (for example, Flask) and a `Procfile` before it can run on Heroku.

## Directory Tree
```
├── clustering
│   ├── dbscan
│   ├── ensemble
│   ├── gmm
│   ├── hdbscan
│   ├── kmeans
│   └── optics
├── data
├── data_generation
├── docs
├── results
├── visualization
├── .gitignore
├── README.md
└── requirements.txt
```

## Bug / Feature Request
Open an issue on the repository's **Issues** tab or mail nithyadharshiniu3@gmail.com, describing what you ran, what you expected and what happened.

## Technologies Used
Python, NumPy, pandas, SciPy, scikit-learn, hdbscan, SHAP, Matplotlib, seaborn

## Team
- Nithya Dharshini
- Sivanuja Sivanandam
- Aditya

## License
No license has been chosen yet.

## Credits
- **Dataset:** synthetic data generated for this project.
- **Research papers:** none listed yet.
- **Mentors:** Mrs. Vidya Selvakumar and Mrs. Kokila.
- **Project report:** [docs/project_report.pdf](docs/project_report.pdf)
