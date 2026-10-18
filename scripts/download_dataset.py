#!/usr/bin/env python3
"""
download_dataset.py
====================
Helper script for obtaining the real CICIDS-2017 dataset.

The dataset (~6 GB, 8 CSV files) is distributed by the Canadian Institute
for Cybersecurity (CIC) and cannot be auto-downloaded without accepting
their usage terms in a browser, so this script does not fetch it silently.
Instead, it:

  1. Prints step-by-step manual download instructions.
  2. Validates any files you've already placed under `data/raw/` against
     the expected CICIDS-2017 schema, so you know your data is ready for
     `python -m src.pipeline --data-dir data/raw`.

Usage:
    python scripts/download_dataset.py            # print instructions
    python scripts/download_dataset.py --validate  # validate data/raw/*.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import RAW_DATA_DIR
from src.data.schema import LABEL_COLUMN, normalize_column_name
from src.logger import get_logger

logger = get_logger(__name__)

INSTRUCTIONS = f"""
=====================================================================
 CICIDS-2017 Dataset — Manual Download Instructions
=====================================================================

The CICIDS-2017 dataset is published by the Canadian Institute for
Cybersecurity (University of New Brunswick) and requires accepting a
usage agreement, so it must be downloaded manually:

  1. Visit: https://www.unb.ca/cic/datasets/ids-2017.html
  2. Follow the site's download instructions (registration / dataset
     request form as required by CIC).
  3. Download the "MachineLearningCSV.zip" archive (the pre-processed,
     CICFlowMeter-labeled CSV files — NOT the raw PCAPs).
  4. Extract all 8 CSV files (one per capture day / scenario) into:

         {RAW_DATA_DIR}

  5. Verify your files with:

         python scripts/download_dataset.py --validate

  6. Train on the real dataset with:

         python -m src.pipeline --data-dir {RAW_DATA_DIR}

-----------------------------------------------------------------
 Don't want to download 6 GB right now?
-----------------------------------------------------------------
Use the built-in synthetic data generator instead — it produces a
schema-identical, statistically realistic stand-in dataset so you can
run the entire pipeline (training, evaluation, SHAP, dashboard) with
zero downloads:

    python -m src.pipeline --use-synthetic --n-rows 60000

=====================================================================
"""


def validate_raw_directory(directory: Path = RAW_DATA_DIR) -> bool:
    csv_files = sorted(directory.glob("*.csv"))
    if not csv_files:
        logger.error("No CSV files found in %s.", directory)
        return False

    all_valid = True
    for path in csv_files:
        try:
            import pandas as pd

            header = pd.read_csv(path, nrows=0)
            columns = [normalize_column_name(c) for c in header.columns]
            if LABEL_COLUMN not in columns:
                logger.error("%s: missing required '%s' column.", path.name, LABEL_COLUMN)
                all_valid = False
            else:
                logger.info("%s: OK (%d columns)", path.name, len(columns))
        except Exception as exc:  # noqa: BLE001
            logger.error("%s: failed to read — %s", path.name, exc)
            all_valid = False

    if all_valid:
        logger.info("✔ All %d CSV file(s) in %s look valid.", len(csv_files), directory)
    else:
        logger.error("✘ Some files failed validation. See errors above.")
    return all_valid


def main() -> None:
    parser = argparse.ArgumentParser(description="CICIDS-2017 dataset helper.")
    parser.add_argument(
        "--validate", action="store_true", help="Validate CSV files already in data/raw/."
    )
    args = parser.parse_args()

    if args.validate:
        ok = validate_raw_directory()
        sys.exit(0 if ok else 1)
    else:
        print(INSTRUCTIONS)


if __name__ == "__main__":
    main()
