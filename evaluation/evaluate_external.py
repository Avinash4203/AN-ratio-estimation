"""External evaluation of Ar and PNS localisation on CEPHA29 (Table 3)."""

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
import torch

from inference import TRAINERS, model_directory, predict_fold
from landmarks import LANDMARKS, centroid, distance, load_segmentation

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "dataset_config.json"
EXTERNAL_LANDMARKS = ("Ar", "PNS")
FOLDS = (0, 1, 2, 3, 4)


def evaluate_predictions(reference, prediction_dir, model, fold, size):
    rows = []
    for case in reference:
        segmentation = load_segmentation(prediction_dir / f"{case['case_id']}.png")
        if segmentation.shape != (size, size):
            raise RuntimeError(f"Unexpected prediction shape for {case['case_id']}")
        row = {"model": model, "fold": fold, "case_id": case["case_id"]}
        for name in EXTERNAL_LANDMARKS:
            # Reference points are scaled to the resized image frame per axis.
            target = (
                float(case[f"{name}_x"]) * size / float(case["width"]),
                float(case[f"{name}_y"]) * size / float(case["height"]),
            )
            predicted = centroid(segmentation, LANDMARKS[name])
            row[f"MRE_{name}"] = (
                "" if predicted is None else distance(target, predicted)
            )
        rows.append(row)
    return rows


def summarise_paired(rows, models):
    """Pooled mean and standard deviation of the error for each landmark."""
    summary = {}
    for name in EXTERNAL_LANDMARKS:
        errors = {
            model: {
                (row["case_id"], row["fold"]): row[f"MRE_{name}"]
                for row in rows
                if row["model"] == model and row[f"MRE_{name}"] != ""
            }
            for model in models
        }
        paired = sorted(set.intersection(*(set(e) for e in errors.values())))
        if len(paired) < 2:
            raise RuntimeError(f"Too few paired predictions for {name}")
        for model in models:
            values = [errors[model][key] for key in paired]
            summary.setdefault(model, {})[name] = {
                "mean": float(np.mean(values)),
                "std": float(np.std(values, ddof=1)),
            }
    return summary


def format_table(summary):
    lines = ["| Model | MRE Ar | MRE PNS |", "|---|---|---|"]
    for model, values in summary.items():
        cells = [
            f"{values[name]['mean']:.3f} ± {values[name]['std']:.3f}"
            for name in EXTERNAL_LANDMARKS
        ]
        lines.append("| " + " | ".join([model, *cells]) + " |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data_dir",
        type=Path,
        required=True,
        help="Output of prepare_external_dataset.py",
    )
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument(
        "--results_root",
        type=Path,
        default=os.environ.get("nnUNet_results"),
        required="nnUNet_results" not in os.environ,
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--reuse_predictions", action="store_true")
    args = parser.parse_args()

    config = json.loads(CONFIG.read_text())
    with open(args.data_dir / "reference.csv", newline="") as f:
        reference = list(csv.DictReader(f))
    images = [
        args.data_dir / "images" / f"{case['case_id']}_0000.png" for case in reference
    ]
    args.output_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for model, trainer in TRAINERS.items():
        model_dir = model_directory(args.results_root, config["dataset_name"], trainer)
        for fold in FOLDS:
            prediction_dir = args.output_dir / trainer / f"fold_{fold}"
            if not args.reuse_predictions:
                predict_fold(
                    model_dir, fold, images, prediction_dir, torch.device(args.device)
                )
            rows += evaluate_predictions(
                reference, prediction_dir, model, fold, config["image_size"]
            )
            print(f"Evaluated {trainer}, fold {fold}")

    with open(args.output_dir / "external_case_level.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = summarise_paired(rows, list(TRAINERS))
    summary_path = args.output_dir / "external_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    table = format_table(summary)
    (args.output_dir / "table3.md").write_text(table + "\n")
    print(table)
    print(f"Evaluation complete: {summary_path}")


if __name__ == "__main__":
    main()
