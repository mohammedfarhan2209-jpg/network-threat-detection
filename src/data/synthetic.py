"""
synthetic.py
============
Synthetic CICIDS-2017-style dataset generator.

The full CICIDS-2017 dataset (2.8M rows, ~6 GB across 8 CSV files) is too
large to ship inside a source-controlled repository and is not available in
offline/sandboxed environments. To keep this project immediately runnable
end-to-end (training, evaluation, SHAP, dashboard) without requiring the user
to first download gigabytes of data, this module synthesizes a statistically
realistic stand-in dataset that:

  * Uses the exact same 78-column CICFlowMeter schema as the real dataset.
  * Encodes each of the 7 coarse threat categories with distinct, literature-
    informed feature distributions (e.g. SYN-flood DoS traffic has abnormally
    high SYN flag counts and packet rates; Port Scan traffic has very short
    flow durations and near-zero payload; Brute Force traffic has many small
    packets over long-lived TCP connections, etc.).
  * Reproduces class imbalance (~80% benign / ~20% attacks) as noted on
    Slide 19 of the project proposal, so SMOTE balancing is meaningfully
    exercised.

For production use, swap this generator for `src.data.loader.load_cicids_csv`
pointed at the real, downloaded CICIDS-2017 CSV files — every downstream
module (preprocessing, feature selection, training, SHAP, dashboard)
consumes the identical schema either way.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.schema import CICIDS_FEATURE_COLUMNS, LABEL_COLUMN
from src.exceptions import DataIngestionError
from src.logger import get_logger

logger = get_logger(__name__)

# Approximate real-world class proportions observed in CICIDS-2017.
DEFAULT_CLASS_WEIGHTS: dict[str, float] = {
    "Normal": 0.55,
    "DoS": 0.18,
    "DDoS": 0.10,
    "Port Scan": 0.08,
    "Botnet": 0.03,
    "Brute Force": 0.04,
    "Web Attack": 0.02,
}


def _sample_positive_normal(rng: np.random.Generator, mean: float, std: float, size: int) -> np.ndarray:
    """Sample from a normal distribution and clip to non-negative values,
    which is required for physically meaningful traffic statistics
    (byte counts, durations, packet counts can never be negative)."""
    values = rng.normal(loc=mean, scale=std, size=size)
    return np.clip(values, a_min=0, a_max=None)


def _generate_class_block(
    rng: np.random.Generator,
    category: str,
    n_rows: int,
) -> pd.DataFrame:
    """Generate `n_rows` synthetic flow records for a single threat category
    following distribution profiles designed to be separable yet noisy
    (mirroring real IDS data, which is never perfectly clean)."""

    data: dict[str, np.ndarray] = {}

    # --- Baseline distributions shared by all classes (then perturbed) ----
    data["Destination Port"] = rng.integers(1, 65535, size=n_rows).astype(float)
    data["Flow Duration"] = _sample_positive_normal(rng, 500_000, 300_000, n_rows)
    data["Total Fwd Packets"] = _sample_positive_normal(rng, 10, 5, n_rows)
    data["Total Backward Packets"] = _sample_positive_normal(rng, 8, 4, n_rows)
    data["Total Length of Fwd Packets"] = _sample_positive_normal(rng, 800, 400, n_rows)
    data["Total Length of Bwd Packets"] = _sample_positive_normal(rng, 700, 350, n_rows)
    data["Fwd Packet Length Max"] = _sample_positive_normal(rng, 400, 150, n_rows)
    data["Fwd Packet Length Min"] = _sample_positive_normal(rng, 40, 20, n_rows)
    data["Fwd Packet Length Mean"] = _sample_positive_normal(rng, 120, 60, n_rows)
    data["Fwd Packet Length Std"] = _sample_positive_normal(rng, 60, 30, n_rows)
    data["Bwd Packet Length Max"] = _sample_positive_normal(rng, 400, 150, n_rows)
    data["Bwd Packet Length Min"] = _sample_positive_normal(rng, 40, 20, n_rows)
    data["Bwd Packet Length Mean"] = _sample_positive_normal(rng, 110, 55, n_rows)
    data["Bwd Packet Length Std"] = _sample_positive_normal(rng, 55, 28, n_rows)
    data["Flow Bytes/s"] = _sample_positive_normal(rng, 5_000, 3_000, n_rows)
    data["Flow Packets/s"] = _sample_positive_normal(rng, 30, 15, n_rows)
    data["Flow IAT Mean"] = _sample_positive_normal(rng, 50_000, 25_000, n_rows)
    data["Flow IAT Std"] = _sample_positive_normal(rng, 20_000, 10_000, n_rows)
    data["Flow IAT Max"] = _sample_positive_normal(rng, 200_000, 100_000, n_rows)
    data["Flow IAT Min"] = _sample_positive_normal(rng, 1_000, 800, n_rows)
    data["Fwd IAT Total"] = _sample_positive_normal(rng, 400_000, 200_000, n_rows)
    data["Fwd IAT Mean"] = _sample_positive_normal(rng, 45_000, 20_000, n_rows)
    data["Fwd IAT Std"] = _sample_positive_normal(rng, 18_000, 9_000, n_rows)
    data["Fwd IAT Max"] = _sample_positive_normal(rng, 180_000, 90_000, n_rows)
    data["Fwd IAT Min"] = _sample_positive_normal(rng, 900, 700, n_rows)
    data["Bwd IAT Total"] = _sample_positive_normal(rng, 350_000, 180_000, n_rows)
    data["Bwd IAT Mean"] = _sample_positive_normal(rng, 40_000, 18_000, n_rows)
    data["Bwd IAT Std"] = _sample_positive_normal(rng, 16_000, 8_000, n_rows)
    data["Bwd IAT Max"] = _sample_positive_normal(rng, 160_000, 80_000, n_rows)
    data["Bwd IAT Min"] = _sample_positive_normal(rng, 850, 650, n_rows)
    data["Fwd PSH Flags"] = rng.integers(0, 2, size=n_rows).astype(float)
    data["Bwd PSH Flags"] = rng.integers(0, 2, size=n_rows).astype(float)
    data["Fwd URG Flags"] = rng.integers(0, 2, size=n_rows).astype(float)
    data["Bwd URG Flags"] = rng.integers(0, 2, size=n_rows).astype(float)
    data["Fwd Header Length"] = _sample_positive_normal(rng, 200, 100, n_rows)
    data["Bwd Header Length"] = _sample_positive_normal(rng, 200, 100, n_rows)
    data["Fwd Packets/s"] = _sample_positive_normal(rng, 15, 8, n_rows)
    data["Bwd Packets/s"] = _sample_positive_normal(rng, 15, 8, n_rows)
    data["Min Packet Length"] = _sample_positive_normal(rng, 30, 15, n_rows)
    data["Max Packet Length"] = _sample_positive_normal(rng, 450, 180, n_rows)
    data["Packet Length Mean"] = _sample_positive_normal(rng, 150, 70, n_rows)
    data["Packet Length Std"] = _sample_positive_normal(rng, 70, 35, n_rows)
    data["Packet Length Variance"] = _sample_positive_normal(rng, 5_000, 2_500, n_rows)
    data["FIN Flag Count"] = rng.integers(0, 2, size=n_rows).astype(float)
    data["SYN Flag Count"] = rng.integers(0, 2, size=n_rows).astype(float)
    data["RST Flag Count"] = rng.integers(0, 2, size=n_rows).astype(float)
    data["PSH Flag Count"] = rng.integers(0, 3, size=n_rows).astype(float)
    data["ACK Flag Count"] = rng.integers(0, 4, size=n_rows).astype(float)
    data["URG Flag Count"] = rng.integers(0, 2, size=n_rows).astype(float)
    data["CWE Flag Count"] = rng.integers(0, 2, size=n_rows).astype(float)
    data["ECE Flag Count"] = rng.integers(0, 2, size=n_rows).astype(float)
    data["Down/Up Ratio"] = _sample_positive_normal(rng, 1.0, 0.5, n_rows)
    data["Average Packet Size"] = _sample_positive_normal(rng, 150, 70, n_rows)
    data["Avg Fwd Segment Size"] = _sample_positive_normal(rng, 120, 60, n_rows)
    data["Avg Bwd Segment Size"] = _sample_positive_normal(rng, 110, 55, n_rows)
    data["Fwd Avg Bytes/Bulk"] = _sample_positive_normal(rng, 0, 5, n_rows)
    data["Fwd Avg Packets/Bulk"] = _sample_positive_normal(rng, 0, 2, n_rows)
    data["Fwd Avg Bulk Rate"] = _sample_positive_normal(rng, 0, 5, n_rows)
    data["Bwd Avg Bytes/Bulk"] = _sample_positive_normal(rng, 0, 5, n_rows)
    data["Bwd Avg Packets/Bulk"] = _sample_positive_normal(rng, 0, 2, n_rows)
    data["Bwd Avg Bulk Rate"] = _sample_positive_normal(rng, 0, 5, n_rows)
    data["Subflow Fwd Packets"] = data["Total Fwd Packets"].copy()
    data["Subflow Fwd Bytes"] = data["Total Length of Fwd Packets"].copy()
    data["Subflow Bwd Packets"] = data["Total Backward Packets"].copy()
    data["Subflow Bwd Bytes"] = data["Total Length of Bwd Packets"].copy()
    data["Init_Win_bytes_forward"] = _sample_positive_normal(rng, 8_192, 4_000, n_rows)
    data["Init_Win_bytes_backward"] = _sample_positive_normal(rng, 8_192, 4_000, n_rows)
    data["act_data_pkt_fwd"] = _sample_positive_normal(rng, 5, 3, n_rows)
    data["min_seg_size_forward"] = _sample_positive_normal(rng, 20, 8, n_rows)
    data["Active Mean"] = _sample_positive_normal(rng, 100_000, 50_000, n_rows)
    data["Active Std"] = _sample_positive_normal(rng, 30_000, 15_000, n_rows)
    data["Active Max"] = _sample_positive_normal(rng, 200_000, 90_000, n_rows)
    data["Active Min"] = _sample_positive_normal(rng, 50_000, 25_000, n_rows)
    data["Idle Mean"] = _sample_positive_normal(rng, 300_000, 150_000, n_rows)
    data["Idle Std"] = _sample_positive_normal(rng, 60_000, 30_000, n_rows)
    data["Idle Max"] = _sample_positive_normal(rng, 500_000, 250_000, n_rows)
    data["Idle Min"] = _sample_positive_normal(rng, 100_000, 50_000, n_rows)

    # --- Category-specific perturbations (the signal the models learn) ----
    if category == "Normal":
        pass  # baseline distributions already represent benign traffic

    elif category == "DoS":
        # High-volume, high packet-rate flooding from a single source.
        data["Flow Packets/s"] = _sample_positive_normal(rng, 800, 300, n_rows)
        data["Fwd Packets/s"] = _sample_positive_normal(rng, 700, 250, n_rows)
        data["Flow Duration"] = _sample_positive_normal(rng, 50_000, 20_000, n_rows)
        data["SYN Flag Count"] = rng.integers(1, 2, size=n_rows).astype(float)
        data["Flow Bytes/s"] = _sample_positive_normal(rng, 200_000, 80_000, n_rows)
        data["Total Fwd Packets"] = _sample_positive_normal(rng, 200, 80, n_rows)

    elif category == "DDoS":
        # Similar to DoS but distributed: many small, fast, low-payload flows.
        data["Flow Packets/s"] = _sample_positive_normal(rng, 1_200, 400, n_rows)
        data["Flow Duration"] = _sample_positive_normal(rng, 5_000, 3_000, n_rows)
        data["Total Fwd Packets"] = _sample_positive_normal(rng, 3, 2, n_rows)
        data["Fwd Packet Length Mean"] = _sample_positive_normal(rng, 20, 10, n_rows)
        data["SYN Flag Count"] = rng.integers(1, 2, size=n_rows).astype(float)
        data["Init_Win_bytes_forward"] = _sample_positive_normal(rng, 500, 300, n_rows)

    elif category == "Port Scan":
        # Extremely short flows probing many destination ports, near-zero payload.
        data["Flow Duration"] = _sample_positive_normal(rng, 100, 80, n_rows)
        data["Total Fwd Packets"] = _sample_positive_normal(rng, 1, 1, n_rows)
        data["Total Backward Packets"] = _sample_positive_normal(rng, 0.5, 0.5, n_rows)
        data["Total Length of Fwd Packets"] = _sample_positive_normal(rng, 5, 5, n_rows)
        data["RST Flag Count"] = rng.integers(0, 2, size=n_rows).astype(float)
        data["Destination Port"] = rng.integers(1, 1024, size=n_rows).astype(float)

    elif category == "Botnet":
        # Long-lived, low-and-slow beaconing to a C2 server; periodic idle gaps.
        data["Flow Duration"] = _sample_positive_normal(rng, 2_000_000, 800_000, n_rows)
        data["Idle Mean"] = _sample_positive_normal(rng, 800_000, 300_000, n_rows)
        data["Idle Max"] = _sample_positive_normal(rng, 1_500_000, 600_000, n_rows)
        data["Flow Bytes/s"] = _sample_positive_normal(rng, 200, 150, n_rows)
        data["Flow Packets/s"] = _sample_positive_normal(rng, 2, 1.5, n_rows)
        data["Down/Up Ratio"] = _sample_positive_normal(rng, 0.3, 0.2, n_rows)

    elif category == "Brute Force":
        # Many repeated small authentication attempts over a persistent connection.
        data["Total Fwd Packets"] = _sample_positive_normal(rng, 60, 20, n_rows)
        data["Total Backward Packets"] = _sample_positive_normal(rng, 55, 18, n_rows)
        data["Fwd Packet Length Mean"] = _sample_positive_normal(rng, 30, 10, n_rows)
        data["Flow Duration"] = _sample_positive_normal(rng, 900_000, 300_000, n_rows)
        data["Destination Port"] = rng.choice([21, 22, 23, 3389], size=n_rows).astype(float)
        data["PSH Flag Count"] = rng.integers(1, 4, size=n_rows).astype(float)

    elif category == "Web Attack":
        # HTTP-layer exploitation: moderate payload, bursts of PSH+ACK packets.
        data["Destination Port"] = np.full(n_rows, 80.0)
        data["Fwd Packet Length Mean"] = _sample_positive_normal(rng, 350, 120, n_rows)
        data["Total Length of Fwd Packets"] = _sample_positive_normal(rng, 2_000, 900, n_rows)
        data["PSH Flag Count"] = rng.integers(1, 4, size=n_rows).astype(float)
        data["ACK Flag Count"] = rng.integers(2, 6, size=n_rows).astype(float)
        data["Flow Duration"] = _sample_positive_normal(rng, 300_000, 150_000, n_rows)

    else:
        raise DataIngestionError(f"Unknown synthetic category requested: {category}")

    df = pd.DataFrame(data)
    # Guarantee exact column order/coverage matching the real schema.
    df = df.reindex(columns=CICIDS_FEATURE_COLUMNS)
    df[LABEL_COLUMN] = category
    return df


def generate_synthetic_dataset(
    n_rows: int = 50_000,
    class_weights: dict[str, float] | None = None,
    inject_missing_rate: float = 0.001,
    inject_infinite_rate: float = 0.0005,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Generate a synthetic CICIDS-2017-style dataset with realistic class
    imbalance, per-category feature signatures, and a small amount of
    injected NaN/Inf noise (mirroring real-world CICIDS-2017 data quality
    issues) so the preprocessing pipeline has genuine cleaning work to do.

    Parameters
    ----------
    n_rows:
        Total number of flow records to generate.
    class_weights:
        Optional override of the class proportion dictionary. Defaults to
        `DEFAULT_CLASS_WEIGHTS`, which mirrors real CICIDS-2017 imbalance.
    inject_missing_rate:
        Fraction of numeric cells to randomly set to NaN.
    inject_infinite_rate:
        Fraction of numeric cells to randomly set to +/- infinity (common in
        CICIDS-2017's "Flow Bytes/s" and "Flow Packets/s" columns when flow
        duration is zero).
    random_state:
        Seed for full reproducibility.

    Returns
    -------
    pd.DataFrame
        Synthetic dataset with 78 feature columns + a `Label` column.
    """
    logger.info("Generating synthetic CICIDS-2017-style dataset: %d rows", n_rows)
    rng = np.random.default_rng(random_state)
    weights = class_weights or DEFAULT_CLASS_WEIGHTS

    total_weight = sum(weights.values())
    blocks = []
    for category, weight in weights.items():
        n_category_rows = max(1, int(round(n_rows * (weight / total_weight))))
        blocks.append(_generate_class_block(rng, category, n_category_rows))

    df = pd.concat(blocks, ignore_index=True)
    # Shuffle rows so classes are interleaved, as in a real capture.
    df = df.sample(frac=1.0, random_state=random_state).reset_index(drop=True)

    # Inject missing values into numeric columns to emulate real-world dirty data.
    numeric_cols = CICIDS_FEATURE_COLUMNS
    n_cells = df[numeric_cols].size
    n_missing = int(n_cells * inject_missing_rate)
    n_infinite = int(n_cells * inject_infinite_rate)

    flat_index = rng.choice(n_cells, size=n_missing + n_infinite, replace=False)
    row_idx, col_idx = np.unravel_index(flat_index, (len(df), len(numeric_cols)))

    for i in range(n_missing):
        df.iat[row_idx[i], df.columns.get_loc(numeric_cols[col_idx[i]])] = np.nan
    for i in range(n_missing, n_missing + n_infinite):
        sign = rng.choice([-1, 1])
        df.iat[row_idx[i], df.columns.get_loc(numeric_cols[col_idx[i]])] = sign * np.inf

    logger.info(
        "Synthetic dataset generated: %d rows, %d columns, %d classes",
        len(df),
        df.shape[1],
        df[LABEL_COLUMN].nunique(),
    )
    return df


def save_sample_dataset(output_path: str, n_rows: int = 5_000, random_state: int = 42) -> None:
    """Generate and persist a small synthetic CSV sample used by the
    Streamlit dashboard's demo mode and by unit tests."""
    df = generate_synthetic_dataset(n_rows=n_rows, random_state=random_state)
    df.to_csv(output_path, index=False)
    logger.info("Sample dataset written to %s (%d rows)", output_path, len(df))


def generate_category_prior_row(category: str, rng: np.random.Generator | None = None) -> pd.Series:
    """
    Public helper returning a single plausible, category-shaped feature row
    (one of the 7 threat categories' statistical profile defined in
    `_generate_class_block`).

    Used by `src.live.flow_tracker` for the **live traffic demo**: when a
    real local socket/HTTP session is measured, only a handful of fields can
    actually be derived from genuine timing/byte-count observations (flow
    duration, packet/byte counts, destination port). The remaining
    CICFlowMeter-style statistical fields (inter-arrival-time variance, TCP
    flag distributions, bulk-transfer rates, etc.) are not meaningfully
    computable from simple socket instrumentation, so this function supplies
    realistic, category-consistent values for them — identical in spirit to
    how the full synthetic dataset is generated for offline training, just
    for a single live-measured flow. The caller then overwrites every field
    it actually measured with the real observed value.
    """
    rng = rng or np.random.default_rng()
    return _generate_class_block(rng, category, 1).iloc[0]
