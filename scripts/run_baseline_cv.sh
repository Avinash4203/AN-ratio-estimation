#!/usr/bin/env bash
# Train nnUNetTrainerAirwayBaseline on all five folds.
set -euo pipefail
: "${nnUNet_extTrainer:?source scripts/setup_env.sh first}"
for fold in 0 1 2 3 4; do
    nnUNetv2_train 1 2d "$fold" -tr nnUNetTrainerAirwayBaseline
done
