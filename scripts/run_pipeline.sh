#!/usr/bin/env bash
# run_pipeline.sh
# ================
# Convenience wrapper to run the full training pipeline end-to-end.
#
# Usage:
#   ./scripts/run_pipeline.sh                 # train on synthetic demo data
#   ./scripts/run_pipeline.sh --real           # train on real data/raw/*.csv
#   ./scripts/run_pipeline.sh --rows 100000    # custom synthetic row count

set -euo pipefail

cd "$(dirname "$0")/.."

USE_REAL=false
N_ROWS=60000

while [[ $# -gt 0 ]]; do
  case "$1" in
    --real)
      USE_REAL=true
      shift
      ;;
    --rows)
      N_ROWS="$2"
      shift 2
      ;;
    *)
      echo "Unknown argument: $1"
      exit 1
      ;;
  esac
done

echo "=================================================================="
echo " Network Traffic Threat Detection — Training Pipeline"
echo "=================================================================="

if [ "$USE_REAL" = true ]; then
  echo "Training on real CICIDS-2017 data from data/raw/ ..."
  python3 -m src.pipeline --data-dir data/raw
else
  echo "Training on synthetic demo data ($N_ROWS rows) ..."
  python3 -m src.pipeline --use-synthetic --n-rows "$N_ROWS"
fi

echo "=================================================================="
echo " Training complete. Launch the dashboard with:"
echo "   streamlit run dashboard/app.py"
echo "=================================================================="
