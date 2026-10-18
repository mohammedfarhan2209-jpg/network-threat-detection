"""Unit tests for src.data.synthetic and src.data.loader label mapping."""

from __future__ import annotations

import numpy as np

from src.config import ATTACK_CATEGORIES
from src.data.loader import _map_label_to_category
from src.data.schema import CICIDS_FEATURE_COLUMNS, LABEL_COLUMN
from src.data.synthetic import generate_synthetic_dataset


def test_generated_dataset_has_expected_schema():
    df = generate_synthetic_dataset(n_rows=300, random_state=1)
    assert list(df.columns[:-1]) == CICIDS_FEATURE_COLUMNS
    assert LABEL_COLUMN in df.columns


def test_generated_dataset_only_contains_known_categories():
    df = generate_synthetic_dataset(n_rows=300, random_state=1)
    assert set(df[LABEL_COLUMN].unique()).issubset(set(ATTACK_CATEGORIES))


def test_generated_dataset_reproducible_with_same_seed():
    df1 = generate_synthetic_dataset(n_rows=200, random_state=7)
    df2 = generate_synthetic_dataset(n_rows=200, random_state=7)
    assert df1.equals(df2)


def test_generated_dataset_contains_missing_and_infinite_values():
    df = generate_synthetic_dataset(n_rows=5000, random_state=1)
    numeric = df.drop(columns=[LABEL_COLUMN])
    assert numeric.isna().sum().sum() > 0
    assert np.isinf(numeric.to_numpy(dtype=float)).sum() > 0


def test_label_mapping_handles_known_cicids_labels():
    assert _map_label_to_category("BENIGN") == "Normal"
    assert _map_label_to_category("DDoS") == "DDoS"
    assert _map_label_to_category("PortScan") == "Port Scan"
    assert _map_label_to_category("DoS Hulk") == "DoS"
    assert _map_label_to_category("FTP-Patator") == "Brute Force"
    assert _map_label_to_category("Web Attack - XSS") == "Web Attack"
    assert _map_label_to_category("Bot") == "Botnet"


def test_label_mapping_falls_back_gracefully_for_unknown_labels():
    result = _map_label_to_category("SomeCompletelyUnknownLabel")
    assert result in ATTACK_CATEGORIES
