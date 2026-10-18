"""
conftest.py
===========
Shared pytest fixtures for the test suite. Uses the synthetic data generator
so the entire suite runs quickly and offline, without requiring the real
(multi-gigabyte) CICIDS-2017 dataset.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.synthetic import generate_synthetic_dataset


@pytest.fixture(scope="session")
def synthetic_df():
    """A moderately sized synthetic dataset shared across tests in a session."""
    return generate_synthetic_dataset(n_rows=4000, random_state=123)


@pytest.fixture(scope="session")
def small_synthetic_df():
    """A small synthetic dataset for fast unit tests."""
    return generate_synthetic_dataset(n_rows=500, random_state=123)
