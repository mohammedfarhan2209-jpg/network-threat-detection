"""
loader.py
=========
Ingestion utilities for the real CICIDS-2017 dataset.

The public CICIDS-2017 release (Canadian Institute for Cybersecurity, 2017)
ships as 8 separate daily CSV files (~6 GB combined, 2.8M rows). Loading all
of them naively with `pandas.read_csv` can exhaust RAM on commodity laptops
(see Slide 19, "Challenges and Solutions" — this crashed initial testing).

This module addresses that with:
  * Chunked reading (`CSV_CHUNK_SIZE` rows at a time) with optional
    sub-sampling per chunk for fast prototyping.
  * Automatic column-name normalisation (the public files inconsistently
    prefix headers with whitespace).
  * Fine-grained label -> coarse threat-category mapping so every file in
    the dataset maps onto the same 7-class target used across the project.
  * Multi-file directory ingestion, concatenating every `*.csv` found under
    `data/raw/`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd

from src.config import CSV_CHUNK_SIZE, RAW_LABEL_TO_CATEGORY, RANDOM_STATE
from src.data.schema import LABEL_COLUMN, normalize_column_name
from src.exceptions import DataIngestionError
from src.logger import get_logger

logger = get_logger(__name__)


def _map_label_to_category(raw_label: str) -> str:
    """Map a raw, fine-grained CICIDS-2017 label to one of the 7 coarse
    threat categories used throughout this project. Falls back to keyword
    matching for labels not present in the exact lookup table, and finally
    to 'Normal' only for explicit benign markers."""
    if not isinstance(raw_label, str):
        return "Normal"

    key = raw_label.strip().upper()
    if key in RAW_LABEL_TO_CATEGORY:
        return RAW_LABEL_TO_CATEGORY[key]

    if "BENIGN" in key or "NORMAL" in key:
        return "Normal"
    if "DDOS" in key:
        return "DDoS"
    if "DOS" in key:
        return "DoS"
    if "PORTSCAN" in key or "PORT SCAN" in key:
        return "Port Scan"
    if "BOT" in key or "INFILTRAT" in key:
        return "Botnet"
    if "PATATOR" in key or "BRUTE" in key:
        return "Brute Force"
    if "WEB ATTACK" in key or "XSS" in key or "SQL" in key:
        return "Web Attack"

    logger.warning("Unrecognised label '%s' encountered; defaulting to 'Normal'", raw_label)
    return "Normal"


def _normalize_dataframe_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.rename(columns={c: normalize_column_name(c) for c in df.columns})
    return df


def load_cicids_csv(
    file_path: str | Path,
    chunksize: Optional[int] = CSV_CHUNK_SIZE,
    sample_frac: Optional[float] = None,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """
    Load a single CICIDS-2017 CSV file, optionally in chunks to bound peak
    memory usage, with optional per-chunk sub-sampling for rapid prototyping
    on very large files.

    Parameters
    ----------
    file_path:
        Path to a raw CICIDS-2017 CSV file.
    chunksize:
        Number of rows to read per chunk. Pass `None` to read the whole file
        at once (only recommended for small/sample files).
    sample_frac:
        If set, randomly retain this fraction of rows from each chunk. Useful
        for building a fast baseline prototype from the full 2.8M-row dataset.
    random_state:
        Seed used for chunk sub-sampling reproducibility.

    Returns
    -------
    pd.DataFrame
        Normalised dataframe with a coarse `Label` column mapped to the 7
        project threat categories.

    Raises
    ------
    DataIngestionError
        If the file does not exist or cannot be parsed.
    """
    path = Path(file_path)
    if not path.exists():
        raise DataIngestionError(f"CICIDS-2017 CSV file not found: {path}")

    logger.info("Loading CICIDS-2017 file: %s (chunksize=%s)", path, chunksize)
    try:
        frames: list[pd.DataFrame] = []
        if chunksize is None:
            df = pd.read_csv(path, low_memory=False)
            df = _normalize_dataframe_columns(df)
            frames.append(df)
        else:
            for chunk in pd.read_csv(path, chunksize=chunksize, low_memory=False):
                chunk = _normalize_dataframe_columns(chunk)
                if sample_frac is not None:
                    chunk = chunk.sample(frac=sample_frac, random_state=random_state)
                frames.append(chunk)

        df = pd.concat(frames, ignore_index=True)
    except Exception as exc:  # noqa: BLE001 - re-raised with rich context
        raise DataIngestionError(f"Failed to parse CSV file {path}: {exc}") from exc

    if LABEL_COLUMN not in df.columns:
        raise DataIngestionError(
            f"Expected label column '{LABEL_COLUMN}' not found in {path}. "
            f"Available columns: {list(df.columns)[:10]}..."
        )

    df[LABEL_COLUMN] = df[LABEL_COLUMN].apply(_map_label_to_category)
    logger.info("Loaded %d rows, %d columns from %s", len(df), df.shape[1], path.name)
    return df


def load_cicids_directory(
    directory: str | Path,
    chunksize: Optional[int] = CSV_CHUNK_SIZE,
    sample_frac: Optional[float] = None,
    random_state: int = RANDOM_STATE,
    file_pattern: str = "*.csv",
) -> pd.DataFrame:
    """
    Load and concatenate every CICIDS-2017 CSV file found in `directory`
    (non-recursive by default). This mirrors the real dataset's layout of
    one file per capture day (Monday..Friday, multiple attack scenarios).

    Raises
    ------
    DataIngestionError
        If the directory does not exist or contains no matching CSV files.
    """
    directory = Path(directory)
    if not directory.exists():
        raise DataIngestionError(f"Raw data directory not found: {directory}")

    csv_files = sorted(directory.glob(file_pattern))
    if not csv_files:
        raise DataIngestionError(
            f"No CSV files matching '{file_pattern}' found in {directory}. "
            "Download the CICIDS-2017 dataset and place the CSV files there, "
            "or use the synthetic data generator for a local demo "
            "(see scripts/generate_sample_data.py)."
        )

    logger.info("Found %d CICIDS-2017 CSV files in %s", len(csv_files), directory)
    frames = [
        load_cicids_csv(f, chunksize=chunksize, sample_frac=sample_frac, random_state=random_state)
        for f in csv_files
    ]
    df = pd.concat(frames, ignore_index=True)
    logger.info("Combined raw dataset: %d rows, %d columns", len(df), df.shape[1])
    return df


def load_uploaded_csv(file_obj_or_path) -> pd.DataFrame:
    """
    Load a user-uploaded CSV (e.g. from the Streamlit file uploader widget)
    for inference. Accepts either a file-like object or a path string.

    Unlike `load_cicids_csv`, this does NOT require a `Label` column, since
    uploaded traffic for inference is typically unlabeled.
    """
    try:
        df = pd.read_csv(file_obj_or_path, low_memory=False)
    except Exception as exc:  # noqa: BLE001
        raise DataIngestionError(f"Failed to read uploaded CSV: {exc}") from exc

    df = _normalize_dataframe_columns(df)
    if LABEL_COLUMN in df.columns:
        df[LABEL_COLUMN] = df[LABEL_COLUMN].apply(_map_label_to_category)

    logger.info("Loaded uploaded CSV: %d rows, %d columns", len(df), df.shape[1])
    return df
