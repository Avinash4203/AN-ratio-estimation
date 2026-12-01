#!/usr/bin/env bash
# Usage: source scripts/setup_env.sh /path/to/workspace
if [ -z "${1:-}" ]; then
    echo "Usage: source scripts/setup_env.sh /path/to/workspace" >&2
    return 1 2>/dev/null || exit 1
fi
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export nnUNet_raw="$1/nnUNet_raw"
export nnUNet_preprocessed="$1/nnUNet_preprocessed"
export nnUNet_results="$1/nnUNet_results"
export nnUNet_extTrainer="$REPO_ROOT/trainers"
mkdir -p "$nnUNet_raw" "$nnUNet_preprocessed" "$nnUNet_results"
