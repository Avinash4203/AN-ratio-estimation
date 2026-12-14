"""Five-fold evaluation of the trained CASEMark models (argmax decoding)."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset import LANDMARK_NAMES, CASEMarkDataset
from model import CASEMark
from train import decode_argmax

CHECKPOINT = "best_argmax.pth"
FLIPS = ((), (-1,), (-2,), (-2, -1))  # mirroring, as nnU-Net does


def ratio(points):
    """||Ar - H|| / ||Ar - PNS|| for points ordered (Ar, H, PNS)."""
    ar, h, pns = points
    denominator = np.linalg.norm(ar - pns)
    return None if denominator < 1e-6 else float(np.linalg.norm(ar - h) / denominator)


@torch.no_grad()
def evaluate_fold(args, fold, val_ids, device):
    model = CASEMark(in_channels=1, num_landmarks=3).to(device)
    checkpoint = torch.load(
        args.model_dir / f"fold_{fold}" / CHECKPOINT,
        map_location=device,
        weights_only=False,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    loader = DataLoader(CASEMarkDataset(args.data_dir / "cases", val_ids), 16)

    predictions, targets = [], []
    for batch in loader:
        image = batch["image"].to(device)
        outputs = 0
        for dims in FLIPS:
            output = model(torch.flip(image, dims) if dims else image)["main"].float()
            outputs = outputs + (torch.flip(output, dims) if dims else output)
        predictions.append(decode_argmax(outputs).cpu().numpy())
        targets.append(batch["coordinates"].numpy())
    predictions = np.concatenate(predictions).astype(np.float64)
    targets = np.concatenate(targets).astype(np.float64)

    rows = []
    for case_id, predicted, target in zip(val_ids, predictions, targets):
        errors = np.linalg.norm(predicted - target, axis=1)
        row = {"case_id": case_id, "fold": fold}
        row.update({f"MRE_{n}": float(e) for n, e in zip(LANDMARK_NAMES, errors)})
        predicted_ratio, target_ratio = ratio(predicted), ratio(target)
        if predicted_ratio is None:
            raise RuntimeError(f"{case_id}: the predicted ratio is undefined")
        difference = predicted_ratio - target_ratio
        row["AN_MSE"] = difference**2
        row["AN_MAPE"] = abs(difference) / target_ratio * 100.0
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data_dir",
        type=Path,
        required=True,
        help="Output of baselines/adenet/prepare_data.py",
    )
    parser.add_argument(
        "--model_dir", type=Path, required=True, help="Output of train.py"
    )
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    splits = json.loads((args.data_dir / "splits_final.json").read_text())
    keys = [f"MRE_{n}" for n in LANDMARK_NAMES] + ["AN_MSE", "AN_MAPE"]

    all_rows, folds = [], []
    for fold in args.folds:
        rows = evaluate_fold(args, fold, splits[fold]["val"], device)
        all_rows.extend(rows)
        means = {key: float(np.mean([row[key] for row in rows])) for key in keys}
        folds.append({"fold": fold, **means})
        print(f"Evaluated CASEMark, fold {fold}")

    across = {}
    for key in keys:
        values = [fold[key] for fold in folds]
        across[key] = {
            "mean": float(np.mean(values)),
            "sd_sample": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
        }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with open(
        args.output_dir / "casemark_case_level_metrics.csv", "w", newline=""
    ) as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)
    summary_path = args.output_dir / "casemark_summary.json"
    summary_path.write_text(
        json.dumps({"folds": folds, "across_fold_mean_sd": across}, indent=2)
    )
    print(json.dumps(across, indent=2))
    print(f"Evaluation complete: {summary_path}")


if __name__ == "__main__":
    main()
