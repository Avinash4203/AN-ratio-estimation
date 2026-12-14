"""Five-fold evaluation of the trained AdeNet models."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from model import AdeNet

LANDMARKS = ("Ar", "H", "PNS")
METRICS = ("MRE_Ar", "MRE_H", "MRE_PNS", "combined_MRE", "AN_MSE", "AN_MAPE")
FLIPS = ((), (-1,), (-2,), (-2, -1))  # mirroring, as nnU-Net does
CASE_FIELDS = (
    "case_id",
    "fold",
    "valid",
    "reason",
    *METRICS,
    "gt_ratio",
    "pred_ratio",
)


def soft_centroid(prob_map):
    """Probability-weighted centroid (x, y)."""
    total = float(prob_map.sum())
    if total <= 1e-12:
        return None
    h, w = prob_map.shape
    xs = np.arange(w, dtype=np.float64)
    ys = np.arange(h, dtype=np.float64)
    x_coord = float(np.sum(prob_map * xs[None, :]) / total)
    y_coord = float(np.sum(prob_map * ys[:, None]) / total)
    return x_coord, y_coord


def distance(p1, p2):
    return float(np.linalg.norm(np.asarray(p1) - np.asarray(p2)))


def evaluate_case(gt, pred):
    for name in LANDMARKS:
        if pred[name] is None:
            return {"valid": False, "reason": f"missing_prediction_{name}"}

    result = {f"MRE_{name}": distance(gt[name], pred[name]) for name in LANDMARKS}

    gt_arpns = distance(gt["Ar"], gt["PNS"])
    pred_arpns = distance(pred["Ar"], pred["PNS"])
    gt_arh = distance(gt["Ar"], gt["H"])
    pred_arh = distance(pred["Ar"], pred["H"])

    if gt_arpns < 1e-6 or pred_arpns < 1e-6 or gt_arh < 1e-6:
        result.update(valid=False, reason="invalid_ratio_geometry")
        return result

    gt_ratio = gt_arh / gt_arpns
    pred_ratio = pred_arh / pred_arpns
    result.update(
        gt_ratio=gt_ratio,
        pred_ratio=pred_ratio,
        AN_MSE=(gt_ratio - pred_ratio) ** 2,
        AN_MAPE=abs((gt_ratio - pred_ratio) / gt_ratio) * 100.0,
        combined_MRE=(result["MRE_Ar"] + result["MRE_H"] + result["MRE_PNS"]) / 3.0,
        valid=True,
        reason="",
    )
    return result


def load_case(case_dir, case_id):
    with np.load(case_dir / f"{case_id}.npz") as data:
        image = data["image"].copy()
        coordinates = data["coordinates"].copy()
    gt = {name: tuple(map(float, coordinates[i])) for i, name in enumerate(LANDMARKS)}
    return image, gt


def predict_coordinates(model, image, device):
    x = torch.from_numpy(image).float()[None, None].to(device)
    with torch.no_grad():
        total = 0
        for dims in FLIPS:
            logits = model(torch.flip(x, dims) if dims else x).float()
            probabilities = torch.softmax(logits.flatten(2), dim=-1).reshape_as(logits)
            total = total + (
                torch.flip(probabilities, dims) if dims else probabilities
            )
    maps = (total / len(FLIPS))[0].cpu().numpy().astype(np.float64)
    return {name: soft_centroid(maps[i]) for i, name in enumerate(LANDMARKS)}


def summarize(rows):
    """Mean of each metric for one fold."""
    valid = [row for row in rows if row["valid"]]
    if not valid:
        raise RuntimeError("No evaluable predictions in this fold")
    return {key: float(np.mean([row[key] for row in valid])) for key in METRICS}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data_dir", type=Path, required=True, help="Output of prepare_data.py"
    )
    parser.add_argument(
        "--model_dir", type=Path, required=True, help="Output of train.py"
    )
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    args = parser.parse_args()

    with open(args.data_dir / "splits_final.json") as f:
        folds = json.load(f)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    all_rows, fold_summaries = [], []
    for fold_id in args.folds:
        checkpoint = torch.load(
            args.model_dir / f"fold_{fold_id}" / "best_softargmax.pth",
            map_location=device,
            weights_only=False,
        )
        model = AdeNet().to(device)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()

        rows = []
        for case_id in sorted(folds[fold_id]["val"]):
            image, gt = load_case(args.data_dir / "cases", case_id)
            pred = predict_coordinates(model, image, device)
            rows.append(
                {"case_id": case_id, "fold": fold_id, **evaluate_case(gt, pred)}
            )

        all_rows.extend(rows)
        fold_summaries.append({"fold": fold_id, **summarize(rows)})
        print(f"Evaluated fold {fold_id}")

    with open(args.output_dir / "adenet_case_level_metrics.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CASE_FIELDS)
        writer.writeheader()
        writer.writerows(all_rows)

    across = {}
    for key in METRICS:
        values = [fold[key] for fold in fold_summaries]
        across[key] = {
            "mean": float(np.mean(values)),
            "sd_sample": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
        }

    summary_path = args.output_dir / "adenet_summary.json"
    with open(summary_path, "w") as f:
        json.dump({"folds": fold_summaries, "across_fold_mean_sd": across}, f, indent=2)
    print(json.dumps(across, indent=2))
    print(f"Evaluation complete: {summary_path}")


if __name__ == "__main__":
    main()
 
