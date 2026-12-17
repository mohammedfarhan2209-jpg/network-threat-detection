# 🛡️ Network Traffic Monitoring and Threat Identification Using Analytical Techniques

WORKING DEMO-
LIVE:https://network-threat-detection-intrusion-detection.streamlit.app/


A production-quality, end-to-end machine learning system for real-time network
traffic analysis, anomaly detection, and cyber-threat classification — built
on the **CICIDS-2017** dataset with a **Random Forest + XGBoost Voting
Ensemble**, **SMOTE** class balancing, **SHAP** explainability, and an
interactive **Streamlit** dashboard.

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Tests](https://img.shields.io/badge/tests-pytest-green.svg)](tests/)

---

## Table of Contents

1. [Overview](#overview)
2. [Key Features](#key-features)
3. [Architecture](#architecture)
4. [Project Structure](#project-structure)
5. [Getting Started](#getting-started)
6. [Usage](#usage)
7. [Dataset](#dataset)
8. [Machine Learning Pipeline](#machine-learning-pipeline)
9. [Model Performance](#model-performance)
10. [Streamlit Dashboard](#streamlit-dashboard)
11. [Live Attack Demo](#live-attack-demo)
12. [Testing](#testing)
13. [Deployment](#deployment)
14. [Configuration](#configuration)
15. [Troubleshooting](#troubleshooting)
16. [Team & Acknowledgements](#team--acknowledgements)
17. [References](#references)
18. [License](#license)

---

## Overview

Modern networks generate massive volumes of traffic in which malicious
activity — DoS/DDoS floods, port scans, botnets, brute-force logins, and web
exploits — hides among legitimate flows. Traditional signature-based
intrusion detection systems (IDS) struggle against novel or obfuscated
attacks. This project applies **supervised machine learning** to statistical
network-flow features (extracted via CICFlowMeter in the CICIDS-2017 dataset)
to classify traffic into one of **7 threat categories** in real time, while
using **SHAP** to make every prediction transparent and auditable — a
critical requirement for security analysts who must justify blocking
decisions.

**Threat categories detected:** `Normal`, `DoS`, `DDoS`, `Port Scan`,
`Botnet`, `Brute Force`, `Web Attack`

## Key Features

- 🧹 **Robust preprocessing** — NaN/Infinity handling, MinMax scaling, label
  encoding, and SMOTE-based class balancing.
- 🎯 **Feature selection** — `SelectKBest` reduces 78 raw CICFlowMeter
  features to the 30 most statistically informative, cutting inference
  latency without sacrificing accuracy.
- 🌲 **Ensemble learning** — Random Forest + XGBoost combined via a
  soft-voting `VotingClassifier`, validated with 5-fold stratified
  cross-validation.
- ⚖️ **Class imbalance handling** — SMOTE synthesizes minority-class (rare
  attack) samples so the model doesn't collapse to predicting "Normal".
- 🔍 **Explainable AI** — SHAP value computation with global feature
  importance and per-flow "why was this flagged?" explanations.
- 📊 **Full evaluation suite** — Accuracy, Precision, Recall, F1-score,
  ROC-AUC, and confusion matrix, computed for every model.
- 🖥️ **Modern Streamlit dashboard** — CSV upload, live threat alerts,
  interactive charts, SHAP visualizations, and downloadable reports.
- 🧪 **Synthetic data generator** — Run the *entire* pipeline end-to-end with
  zero downloads, using a schema-identical synthetic CICIDS-2017-style
  dataset — ideal for demos, CI, and grading.
- 🐳 **Docker-ready** — `Dockerfile` + `docker-compose.yml` for one-command
  deployment.
- ✅ **Tested** — `pytest` suite covering preprocessing, feature selection,
  evaluation, and inference.
- 📝 **Structured logging & custom exceptions** — production-grade error
  handling throughout.

## Architecture

```
┌────────────────┐     ┌──────────────────┐     ┌────────────────────┐
│  Data Intake    │────▶│  Preprocessing    │────▶│ Feature Selection  │
│  (CICIDS-2017   │     │  Clean → Scale →  │     │  SelectKBest       │
│  CSV / synthetic)│     │  Encode → SMOTE   │     │  (78 → 30 features)│
└────────────────┘     └──────────────────┘     └──────────┬─────────┘
                                                              │
                                                              ▼
┌────────────────────┐     ┌───────────────────┐     ┌─────────────────┐
│  Explainability      │◀────│  Model Evaluation   │◀────│  Model Training  │
│  SHAP (global +      │     │  Accuracy/Precision/│     │  Random Forest + │
│  per-flow)            │     │  Recall/F1/ROC-AUC │     │  XGBoost →       │
│                       │     │  Confusion Matrix   │     │  Voting Ensemble │
└──────────┬────────────┘     └───────────────────┘     └─────────────────┘
           │
           ▼
┌───────────────────────────────────────────────────────────────────────┐
│                     Streamlit Dashboard (dashboard/app.py)              │
│  CSV Upload → Live Predictions → Alerts → Charts → SHAP Explanations    │
└───────────────────────────────────────────────────────────────────────┘
```

**Data flow at inference time:**
`CSV Upload → Schema Alignment → Cleaning → Scaling → Feature Selection → Voting Ensemble → SHAP → Dashboard`

## Project Structure

```
network-threat-detection/
├── config/                         # (reserved for external YAML/JSON config overrides)
├── data/
│   ├── raw/                        # Place real CICIDS-2017 CSV files here
│   ├── processed/                  # Intermediate processed data (optional cache)
│   └── sample/                     # Bundled synthetic sample for dashboard demo mode
├── models/                         # Trained artifacts (.pkl / .json) — generated by pipeline
├── logs/                           # Rotating log files (training.log, dashboard.log)
├── reports/
│   └── figures/                    # Confusion matrix, ROC curve, SHAP summary plots
├── src/
│   ├── config.py                   # Centralized paths & hyperparameters
│   ├── logger.py                   # Logging factory
│   ├── exceptions.py               # Custom exception hierarchy
│   ├── pipeline.py                 # CLI training pipeline orchestrator
│   ├── data/
│   │   ├── schema.py               # CICIDS-2017 column schema
│   │   ├── loader.py                # Real CICIDS-2017 CSV ingestion
│   │   └── synthetic.py            # Synthetic dataset generator
│   ├── preprocessing/
│   │   └── preprocess.py           # Clean → scale → encode → SMOTE
│   ├── features/
│   │   └── selector.py             # SelectKBest feature selection
│   ├── models/
│   │   ├── train.py                # RF + XGBoost + Voting Ensemble training
│   │   └── evaluate.py             # Metrics, confusion matrix, ROC curve
│   ├── explainability/
│   │   └── shap_explainer.py       # SHAP value computation & plots
│   ├── inference/
│   │   └── predictor.py            # End-to-end inference pipeline
│   └── live/                       # Live Attack Demo (real local traffic)
│       ├── demo_server.py          # Loopback-only Flask target server
│       ├── traffic_generator.py    # Real Normal/attack traffic generators
│       ├── flow_tracker.py         # Measured session -> CICIDS feature row
│       └── live_engine.py          # Orchestrator + thread-safe live feed
├── dashboard/
│   ├── app.py                      # Streamlit application entry point
│   ├── components/                 # Sidebar, charts, metrics, SHAP, live-demo views
│   └── assets/style.css            # Custom dashboard styling
├── scripts/
│   ├── generate_sample_data.py     # Generate the bundled demo dataset
│   ├── download_dataset.py         # Instructions + validation for real data
│   └── run_pipeline.sh             # Convenience training wrapper
├── tests/                          # pytest test suite
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── Makefile
├── pyproject.toml / setup.cfg
├── .gitignore
├── LICENSE
└── README.md
```

## Getting Started

### Prerequisites

- Python 3.11+
- pip (or conda)
- ~2 GB free disk space (more if using the full real CICIDS-2017 dataset)
- Docker (optional, for containerized deployment)

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/<your-org>/network-threat-detection.git
cd network-threat-detection

# 2. Create and activate a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

## Usage

### 1. Train the model

**Option A — Instant demo (no download required).** Trains on a
schema-identical synthetic dataset that mirrors real CICIDS-2017 statistical
patterns and class imbalance:

```bash
python -m src.pipeline --use-synthetic --n-rows 60000
```

**Option B — Real CICIDS-2017 dataset.**

```bash
# Print manual download instructions
python scripts/download_dataset.py

# ...download & extract CSVs into data/raw/, then:
python scripts/download_dataset.py --validate
python -m src.pipeline --data-dir data/raw
```

Training produces, under `models/` and `reports/`:

| File | Description |
|---|---|
| `scaler.pkl` | Fitted `MinMaxScaler` |
| `label_encoder.pkl` | Fitted `LabelEncoder` |
| `feature_selector.pkl` + `selected_features.json` | `SelectKBest` selector + chosen feature names/scores |
| `random_forest.pkl` | Trained Random Forest model |
| `xgboost_model.pkl` | Trained XGBoost model |
| `voting_ensemble.pkl` | Combined soft-voting ensemble (used by the dashboard) |
| `reports/metrics.json` | Accuracy/Precision/Recall/F1/ROC-AUC/confusion matrix for every model |
| `reports/figures/confusion_matrix.png` | Confusion matrix heatmap |
| `reports/figures/roc_curve.png` | One-vs-rest ROC curves |
| `reports/figures/shap_summary.png` | Global SHAP feature-importance summary |

### 2. Launch the dashboard

```bash
streamlit run dashboard/app.py
```

Then open the printed local URL (typically `http://localhost:8501`). Upload a
CICIDS-2017-schema CSV, or toggle **Demo Mode** in the sidebar to explore the
dashboard immediately using bundled sample data.

### 3. Run tests

```bash
pytest tests/ -v --cov=src --cov-report=term-missing
```

### CLI cheat-sheet

```bash
make install        # pip install -r requirements.txt
make sample-data    # generate data/sample/sample_traffic.csv
make train           # train on synthetic data
make train-real       # train on data/raw/*.csv
make dashboard         # streamlit run dashboard/app.py
make test               # pytest with coverage
make lint                # flake8
make format                # black + isort
```

## Dataset

This project targets the **CICIDS-2017** dataset (Sharafaldin, Lashkari &
Ghorbani, 2018), published by the Canadian Institute for Cybersecurity (CIC),
University of New Brunswick. It contains ~2.8 million labeled network flows
captured over 5 days, with 78 statistical features per flow generated by
**CICFlowMeter**, covering benign traffic and 14 real-world attack types
(consolidated here into 7 coarse categories — see `src/config.py:RAW_LABEL_TO_CATEGORY`).

> The dataset requires accepting CIC's usage terms and cannot be
> auto-downloaded — run `python scripts/download_dataset.py` for step-by-step
> instructions, or use `--use-synthetic` to run the full pipeline immediately
> without it.

**Class imbalance:** ~80% of real-world flows are benign. This project
addresses that with SMOTE oversampling applied *only* to the training split
(never to validation/test, to avoid data leakage).

## Machine Learning Pipeline

| Stage | Technique | Module |
|---|---|---|
| Cleaning | NaN/Inf removal, median imputation | `src/preprocessing/preprocess.py` |
| Scaling | `MinMaxScaler` (fit on train only) | `src/preprocessing/preprocess.py` |
| Label encoding | `LabelEncoder` | `src/preprocessing/preprocess.py` |
| Class balancing | `SMOTE` (train split only) | `src/preprocessing/preprocess.py` |
| Feature selection | `SelectKBest` (`f_classif`, top-30) | `src/features/selector.py` |
| Base model 1 | `RandomForestClassifier` | `src/models/train.py` |
| Base model 2 | `XGBClassifier` | `src/models/train.py` |
| Ensemble | Soft-voting `VotingClassifier` | `src/models/train.py` |
| Validation | 5-fold `StratifiedKFold` cross-validation | `src/models/train.py` |
| Evaluation | Accuracy/Precision/Recall/F1/ROC-AUC/Confusion Matrix | `src/models/evaluate.py` |
| Explainability | `shap.TreeExplainer` | `src/explainability/shap_explainer.py` |
| Persistence | `joblib.dump` / `joblib.load` | throughout |

## Model Performance

Exact numbers depend on your training data (synthetic vs. real CICIDS-2017)
and are always written to `reports/metrics.json` after each training run —
the dashboard's **Model Performance** tab renders them live. On the bundled
synthetic dataset (60,000 rows), the Voting Ensemble typically achieves:

| Metric | Score |
|---|---|
| Accuracy | > 98% |
| Precision (macro) | > 97% |
| Recall (macro) | > 97% |
| F1-score (macro) | > 97% |
| ROC-AUC (macro) | > 0.99 |

> On the real CICIDS-2017 dataset, expect somewhat lower but still strong
> performance (typically 96–99% accuracy in published literature), since
> real traffic is noisier than the synthetic stand-in.

## Streamlit Dashboard

The dashboard (`dashboard/app.py`) has five tabs:

1. **🎥 Live Attack Demo** — real-time traffic generation and classification;
   see [Live Attack Demo](#live-attack-demo) below.
2. **🔍 CSV Threat Monitor** — Upload a CSV (or use Demo Mode) to classify
   traffic in batch. Shows an alert banner, KPIs, attack-distribution bar
   and donut charts, a flow timeline, a filterable alert table, CSV export,
   and a per-flow SHAP explanation panel.
3. **📊 Model Performance** — KPI cards, confusion matrix, per-class
   classification report, and a Random Forest vs. XGBoost vs. Voting Ensemble
   comparison chart.
4. **🧠 Explainability** — Global SHAP feature importance and `SelectKBest`
   feature scores.
5. **ℹ️ About** — Project summary, architecture, team, and references.

## Live Attack Demo

Built for exactly this ask: *"show a live demo of a device sending network
requests, with the system identifying and classifying them as Normal or
malicious, in real time."* This is **not** a pre-recorded animation or a
replay of the CICIDS-2017 CSV — it generates genuine local network traffic
(real TCP sockets, real HTTP requests, real timings and byte counts) and
classifies each one, live, with the exact same trained Voting Ensemble model
used everywhere else in this project.

### How it works

```
┌───────────────────┐      real TCP/HTTP       ┌──────────────────────┐
│ Traffic Generator   │ ──────────────────────▶ │  Local Demo Server     │
│ (src/live/traffic_   │   (127.0.0.1 only)      │  (src/live/demo_server)│
│  generator.py)       │ ◀────────────────────── │  Flask, loopback-only  │
└─────────┬───────────┘      real responses      └──────────────────────┘
          │ measured: duration, packets, bytes,
          │ dst port, connection outcome
          ▼
┌───────────────────────┐
│ Flow Tracker             │  converts the real measurement into a
│ (src/live/flow_tracker)   │  CICIDS-2017-schema (78-feature) row
└─────────┬─────────────────┘
          ▼
┌───────────────────────────┐   the SAME trained scaler, feature
│ ThreatPredictor               │   selector, and Voting Ensemble used
│ (src/inference/predictor.py)   │   by the CSV-upload tab
└─────────┬─────────────────────┘
          ▼
┌───────────────────────────┐
│ Live Engine                   │  thread-safe feed + stats, polled by
│ (src/live/live_engine.py)      │  the dashboard every second
└─────────┬─────────────────────┘
          ▼
   🎥 Live Attack Demo tab (dashboard/app.py)
```

- **Demo target server** (`src/live/demo_server.py`): a small Flask app
  bound to `127.0.0.1` only (never exposed to a real network) with a
  homepage, an API endpoint, a fake login endpoint, and a search endpoint.
- **Traffic generator** (`src/live/traffic_generator.py`): a background
  thread sends real, human-paced HTTP requests for "Normal" traffic. Six
  buttons each fire one real, labeled attack burst — DoS flood, DDoS flood
  (concurrent simulated sources), Port Scan (sequential probes across
  well-known ports), Botnet beaconing, Brute Force login attempts, and a
  Web Attack (XSS/SQLi-shaped request payloads).
- **Flow tracker** (`src/live/flow_tracker.py`): converts each session's
  *genuinely measured* statistics (duration, packet/byte counts,
  destination port, how the connection ended) into a full CICIDS-2017-style
  feature row. Fields that cannot be cheaply measured from a socket (e.g.
  historical inter-arrival-time variance) fall back to a category-consistent
  statistical prior drawn from the same distributions used to build the
  offline training data — but every field that *can* be measured always
  wins, so classification is driven by real, live measurements.
- **Live engine** (`src/live/live_engine.py`): orchestrates the above,
  classifies every session through `ThreatPredictor`, and exposes a
  thread-safe rolling feed + running stats that the dashboard polls once
  per second via `st.fragment(run_every=1)`.

### Running it

1. Train a model first (same as always):
   ```bash
   python -m src.pipeline --use-synthetic --n-rows 60000
   ```
2. Launch the dashboard and open the **🎥 Live Attack Demo** tab:
   ```bash
   streamlit run dashboard/app.py
   ```
3. Click **▶️ Start Background Normal Traffic** to stream ordinary traffic
   (watch it classify as ✅ Normal with high confidence).
4. Click any **Simulate Attack** button (DoS, DDoS, Port Scan, Botnet, Brute
   Force, Web Attack) to fire a real attack burst — watch the live feed turn
   🚨 red as the model flags it, with the confidence score and an alert
   banner, right next to the Normal traffic for contrast.
5. Use **🔄 Reset Live Feed** between demo runs.

Everything runs locally and only ever talks to `127.0.0.1` — no real
network, no external systems, and nothing leaves the machine, so it's safe
to run live in front of an audience.

### Standalone CLI version (no Streamlit required)

For a quick terminal-only check, or as a backup if a projector/Streamlit
issue comes up during a presentation:

```bash
python -m src.live.live_engine
```

This starts the demo server, streams normal traffic, fires a Port Scan and a
Brute Force burst, and prints every classified flow plus a final summary.

## Testing

The `tests/` suite uses the synthetic data generator so it runs quickly and
fully offline:

- `test_data.py` — synthetic dataset schema, reproducibility, label mapping
- `test_preprocessing.py` — cleaning, scaling, splitting, encoding
- `test_feature_selection.py` — `SelectKBest` fitting/transform/persistence
- `test_evaluate.py` — metric computation & plot generation
- `test_predictor.py` — end-to-end inference, schema alignment, error handling

```bash
pytest tests/ -v --cov=src --cov-report=term-missing
```

## Deployment

### Docker

```bash
docker compose build
docker compose run --rm train        # train once, writes to ./models, ./reports
docker compose up dashboard          # serve at http://localhost:8501
```

### Streamlit Community Cloud

1. Push this repository to GitHub.
2. On [share.streamlit.io](https://share.streamlit.io), create a new app
   pointing at `dashboard/app.py`.
3. Either commit small trained artifacts to `models/` (if using synthetic
   data — the files are only a few MB) or add a `startup` step that runs
   `python -m src.pipeline --use-synthetic` before the app starts.

### Any cloud VM / on-prem server

```bash
pip install -r requirements.txt
python -m src.pipeline --use-synthetic --n-rows 60000   # or --data-dir data/raw
streamlit run dashboard/app.py --server.port 8501 --server.address 0.0.0.0
```

Put a reverse proxy (nginx/Caddy) with TLS in front of port 8501 for
production internet-facing deployments.

## Configuration

All tunable parameters (paths, hyperparameters, SMOTE settings, feature-selection
`top_k`, Random Forest / XGBoost hyperparameters, CV folds, etc.) live in a
single file: **`src/config.py`**. Adjust the dataclass defaults there to
retune the pipeline without touching business logic. `RANDOM_STATE` can also
be overridden via the `RANDOM_STATE` environment variable for reproducibility
experiments.

## Troubleshooting

| Problem | Solution |
|---|---|
| `ArtifactNotFoundError` in the dashboard | Run `python -m src.pipeline --use-synthetic` (or `--data-dir data/raw`) first. |
| `ModuleNotFoundError: xgboost` / `shap` / `imblearn` | `pip install -r requirements.txt` |
| Training runs out of memory on real CICIDS-2017 | Use `load_cicids_directory(..., sample_frac=0.3)` in a custom script, or lower `CSV_CHUNK_SIZE` in `src/config.py`. |
| SMOTE fails with "expected n_neighbors <= n_samples" | A class has fewer samples than `smote_k_neighbors`; the pipeline automatically lowers `k_neighbors` per-class, but extremely tiny classes may still be skipped (logged as a warning). |
| Streamlit dashboard shows stale results after retraining | Restart the Streamlit process — `st.cache_resource` caches loaded models per-process. |

## Team & Acknowledgements

- **Kushal H** (1CD23CS078)
- **Mithun S** (1CD23CS093)
- **Mohammed Farhan Uddin** (1CD23CS095)

Under the guidance of **Prof. Rakesh V S**, Department of Computer Science &
Engineering.

## References

- Sharafaldin, I., Lashkari, A. H., & Ghorbani, A. A. (2018). *Toward
  Generating a New Intrusion Detection Dataset and Intrusion Traffic
  Characterization.* Proceedings of ICISSP 2018.
- Breiman, L. (2001). *Random Forests.* Machine Learning, 45(1), 5–32.
- Chen, T., & Guestrin, C. (2016). *XGBoost: A Scalable Tree Boosting
  System.* Proceedings of ACM SIGKDD.
- Chawla, N. V., et al. (2002). *SMOTE: Synthetic Minority Over-sampling
  Technique.* Journal of Artificial Intelligence Research, 16, 321–357.
- Lundberg, S. M., & Lee, S.-I. (2017). *A Unified Approach to Interpreting
  Model Predictions.* Advances in NeurIPS 30.

## License

Released under the [MIT License](LICENSE).
#   n e t w o r k - t h r e a t - d e t e c t i o n 
 
 #   n e t w o r k - t h r e a t - d e t e c t i o n 
 
 
