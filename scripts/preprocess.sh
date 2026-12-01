#!/usr/bin/env bash
# Extract the dataset fingerprint and preprocess with the plans used in the study.
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DATASET="${nnUNet_preprocessed:?source scripts/setup_env.sh first}/Dataset001_Airway"
nnUNetv2_extract_fingerprint -d 1 --verify_dataset_integrity
cp "$REPO_ROOT/configs/plans.json" "$DATASET/nnUNetPlans.json"
cp "${nnUNet_raw:?}/Dataset001_Airway/dataset.json" "$DATASET/dataset.json"
nnUNetv2_preprocess -d 1 -c 2d
