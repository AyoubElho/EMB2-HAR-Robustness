#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
DATA_PATH="${1:-../UCI HAR Dataset}"
RESULT_PATH="${2:-experiments/results/loso_complet}"
EXPORT_PATH="${3:-artifacts/export_final_fixe}"
python -m src.run_experiment --data "$DATA_PATH" --output "$RESULT_PATH"
python -m src.summarize "$RESULT_PATH/results.csv"
python -m src.visualization "$RESULT_PATH" --output reports/figures_loso
# Example fixed before looking at the test result; not best-fold selection.
python -m src.export_tflite --data "$DATA_PATH" --output "$EXPORT_PATH" --subject 1 --seed 11 --strategy rotation --epochs 30
