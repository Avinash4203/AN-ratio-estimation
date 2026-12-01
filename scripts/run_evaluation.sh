#!/usr/bin/env bash
# Reproduce Tables 1-3.
# Usage: bash scripts/run_evaluation.sh ANNOTATIONS_JSON CEPHA29_VALID_DIR OUTPUT_DIR
set -euo pipefail
if [ "$#" -ne 3 ]; then
    echo "Usage: $0 ANNOTATIONS_JSON CEPHA29_VALID_DIR OUTPUT_DIR" >&2
    exit 1
fi
: "${nnUNet_raw:?source scripts/setup_env.sh first}"
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
ANNOTATIONS="$1"
EXTERNAL="$2"
OUTPUT="$3"

python "$REPO_ROOT/evaluation/agreement_analysis.py" \
    --annotations "$ANNOTATIONS" \
    --case_mapping "$nnUNet_raw/Dataset001_Airway/filename_to_case.json" \
    --output_dir "$OUTPUT/agreement"

python "$REPO_ROOT/evaluation/evaluate_cross_validation.py" \
    --output_dir "$OUTPUT/cross_validation"

python "$REPO_ROOT/data_preparation/prepare_external_dataset.py" \
    --split_dir "$EXTERNAL" --output_dir "$OUTPUT/external_data"

python "$REPO_ROOT/evaluation/evaluate_external.py" \
    --data_dir "$OUTPUT/external_data" --output_dir "$OUTPUT/external"
