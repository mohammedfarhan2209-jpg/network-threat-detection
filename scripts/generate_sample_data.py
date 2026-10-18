#!/usr/bin/env python3
"""
generate_sample_data.py
========================
Generates the small synthetic CICIDS-2017-style CSV bundled with the repo
under `data/sample/sample_traffic.csv`. This file powers:

  * The Streamlit dashboard's "Demo Mode" toggle.
  * Fast unit tests that don't require the full dataset.

Usage:
    python scripts/generate_sample_data.py
    python scripts/generate_sample_data.py --n-rows 10000 --output data/sample/custom.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import SAMPLE_DATASET_PATH
from src.data.synthetic import save_sample_dataset
from src.logger import get_logger

logger = get_logger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a synthetic sample dataset.")
    parser.add_argument("--n-rows", type=int, default=5000, help="Number of rows to generate.")
    parser.add_argument(
        "--output", type=str, default=str(SAMPLE_DATASET_PATH), help="Output CSV path."
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    args = parser.parse_args()

    save_sample_dataset(args.output, n_rows=args.n_rows, random_state=args.seed)
    logger.info("Done. Sample dataset ready at %s", args.output)


if __name__ == "__main__":
    main()
