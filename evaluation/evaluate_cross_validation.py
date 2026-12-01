"""Five-fold evaluation of the nnU-Net and nnU-Net + PDM models (Table 2)."""

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
import torch

from inference import CHECKPOINT, TRAINERS, model_directory, predict_fold
from landmarks import LANDMARKS, centroid, distance, load_segmentation

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "dataset_config.json"
METRICS = ("MRE_Ar", "MRE_H", "MRE_PNS", "AN_MSE", "AN_MAPE")
CASE_FIELDS = (
    "trainer",
    "fold",
    "case",
    "valid",
    "reason",
    "MRE_PNS",
    "MRE_Ar",
    "MRE_H",
    "gt_ratio",
    "pred_ratio",
    "AN_MSE",
    "AN_MAPE",
    "gt_arpns",
    "pred_arpns",
    "gt_arh",
    "pred_arh",
)


def evaluate_case(gt_seg, pred_seg):
    """Per-case metrics."""
    gt = {name: centroid(gt_seg, label) for name, label in LANDMARKS.items()}
    pred = {name: centroid(pred_seg, label) for name, label in LANDMARKS.items()}
    if any(point is None for point in (*gt.values(), *pred.values())):
        return {"valid": False, "reason": "missing_landmark"}

    result = {f"MRE_{name}": distance(gt[name], pred[name]) for name in LANDMARKS}
    for prefix, points in (("gt", gt), ("pred", pred)):
        result[f"{prefix}_arpns"] = distance(points["Ar"], points["PNS"])
        result[f"{prefix}_arh"] = distance(points["Ar"], points["H"])
    if min(result["gt_arpns"], result["pred_arpns"], result["gt_arh"]) < 1e-6:
        result.update(valid=False, reason="invalid_ratio_geometry")
        return result

    # R3 = ||Ar - H|| / ||Ar - PNS||
    gt_ratio = result["gt_arh"] / result["gt_arpns"]
    pred_ratio = result["pred_arh"] / result["pred_arpns"]
    result.update(
        gt_ratio=gt_ratio,
        pred_ratio=pred_ratio,
        AN_MSE=(gt_ratio - pred_ratio) ** 2,
        AN_MAPE=abs((gt_ratio - pred_ratio) / gt_ratio) * 100.0,
        valid=True,
        reason="",
    )
    return result


def summarise_fold(rows):
    """Mean of each metric for one fold."""
    valid = [row for row in rows if row["valid"]]
    if not valid:
        raise RuntimeError("No evaluable predictions in this fold")
    summary = {}
    for key in METRICS:
        summary[key] = float(np.mean([row[key] for row in valid]))
    return summary


def summarise_folds(fold_summaries):
    """Mean and sample standard deviation of the fold-level means."""
    summary = {}
    for key in METRICS:
        values = [fold[key] for fold in fold_summaries]
        summary[f"{key}_mean"] = float(np.mean(values))
        summary[f"{key}_std"] = (
            float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
        )
    return summary


def format_table(results):
    header = "| Model | MRE Ar | MRE H | MRE PNS | AN-MSE (x1e-3) | AN-MAPE (%) |"
    lines = [header, "|---" * 6 + "|"]
    scales = {"AN_MSE": 1e3}
    digits = {"AN_MAPE": 2}
    for result in results:
        cells = [result["model"]]
        for key in METRICS:
            scale = scales.get(key, 1.0)
            places = digits.get(key, 3)
            mean = result[f"{key}_mean"] * scale
            std = result[f"{key}_std"] * scale
            cells.append(f"{mean:.{places}f} ± {std:.{places}f}")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def save_case_rows(rows, path):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CASE_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def evaluate_model(trainer, args, dataset, splits):
    raw_dir = args.raw_root / dataset
    model_dir = model_directory(args.results_root, dataset, trainer)
    all_rows, fold_summaries = [], []
    for fold in args.folds:
        cases = sorted(splits[fold]["val"])
        prediction_dir = args.output_dir / trainer / f"fold_{fold}"
        if not args.reuse_predictions:
            images = [raw_dir / "imagesTr" / f"{case}_0000.png" for case in cases]
            missing = [str(path) for path in images if not path.exists()]
            if missing:
                raise FileNotFoundError(f"Missing validation image: {missing[0]}")
            predict_fold(
                model_dir, fold, images, prediction_dir, torch.device(args.device)
            )
        rows = []
        for case in cases:
            row = evaluate_case(
                load_segmentation(raw_dir / "labelsTr" / f"{case}.png"),
                load_segmentation(prediction_dir / f"{case}.png"),
            )
            row.update(trainer=trainer, fold=fold, case=case)
            rows.append(row)
        all_rows.extend(rows)
        fold_summaries.append({"fold": fold, **summarise_fold(rows)})
        print(f"Evaluated {trainer}, fold {fold}")
    save_case_rows(all_rows, args.output_dir / f"{trainer}_case_level_metrics.csv")
    return fold_summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("raw", "preprocessed", "results"):
        parser.add_argument(
            f"--{name}_root",
            type=Path,
            default=os.environ.get(f"nnUNet_{name}"),
            required=f"nnUNet_{name}" not in os.environ,
        )
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--reuse_predictions", action="store_true")
    args = parser.parse_args()

    dataset = json.loads(CONFIG.read_text())["dataset_name"]
    with open(args.preprocessed_root / dataset / "splits_final.json") as f:
        splits = json.load(f)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for label, trainer in TRAINERS.items():
        folds = evaluate_model(trainer, args, dataset, splits)
        results.append(
            {"model": label, "trainer": trainer, "folds": folds}
            | summarise_folds(folds)
        )

    summary_path = args.output_dir / "five_fold_summary.json"
    with open(summary_path, "w") as f:
        json.dump({"checkpoint": CHECKPOINT, "results": results}, f, indent=2)
    table = format_table(results)
    (args.output_dir / "table2.md").write_text(table + "\n")
    print(table)
    print(f"Evaluation complete: {summary_path}")


if __name__ == "__main__":
    main()
