"""Evaluation of the best U-Net checkpoint of each fold."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from dataset import fold_file_names
from metrics import evaluate_model
from model import UNet
from train import CHECKPOINT, add_data_arguments, make_loader, split_paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_arguments(parser)
    parser.add_argument("--model_dir", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    args = parser.parse_args()

    splits_path, mapping_path = split_paths(args)
    device = torch.device(args.device)
    rows = []
    for fold in args.folds:
        _, val_files = fold_file_names(splits_path, mapping_path, fold)
        model = UNet().to(device)
        checkpoint = args.model_dir / f"fold_{fold}" / CHECKPOINT
        model.load_state_dict(
            torch.load(checkpoint, map_location=device, weights_only=True)
        )
        loader = make_loader(args, val_files, False, False)
        rows.append({"fold": fold, **evaluate_model(model, loader, device)})
        print(f"Evaluated U-Net, fold {fold}")

    summary = {}
    for key in rows[0]:
        if key == "fold":
            continue
        values = [row[key] for row in rows]
        summary[f"{key}_mean"] = float(np.mean(values))
        summary[f"{key}_std"] = (
            float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with open(args.output_dir / "unet_fold_metrics.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary_path = args.output_dir / "unet_summary.json"
    summary_path.write_text(json.dumps({"folds": rows, **summary}, indent=2))
    for key, value in summary.items():
        print(f"{key}: {value:.6f}")
    print(f"Evaluation complete: {summary_path}")


if __name__ == "__main__":
    main()
