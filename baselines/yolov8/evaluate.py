"""Five-fold evaluation of the trained YOLOv8-Pose models."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image
from ultralytics import YOLO

LANDMARKS = ["Ar", "H", "PNS"]
METRICS = ("MRE_Ar", "MRE_H", "MRE_PNS", "AN_MSE", "AN_MAPE")
CHECKPOINT = "best_mre.pt"
# (flip x, flip y): mirroring, as nnU-Net does
FLIPS = ((False, False), (True, False), (False, True), (True, True))
CASE_FIELDS = (
    "case_id",
    "fold",
    "detected",
    "confidence",
    *(
        f"{kind}_{name}_{axis}"
        for name in LANDMARKS
        for kind in ("pred", "gt")
        for axis in ("x", "y")
    ),
    *(f"error_{name}" for name in LANDMARKS),
    "gt_ratio",
    "pred_ratio",
    "AN_MSE",
    "AN_MAPE",
)


def load_ground_truth(case_dir, case_id):
    with np.load(case_dir / f"{case_id}.npz") as data:
        coords = data["coordinates"].astype(np.float32)
    if coords.shape != (3, 2):
        raise ValueError(f"{case_id}: unexpected ground truth shape")
    return coords


def predict(checkpoint, image_paths, device):
    """Keypoints of the most confident instance per image, or None."""
    model = YOLO(str(checkpoint))
    results = model.predict(
        source=image_paths,
        imgsz=256,
        conf=0.001,
        iou=0.7,
        max_det=10,
        device=device,
        stream=True,
        verbose=False,
    )
    predictions = {}
    for result in results:
        case_id = Path(result.path).stem
        if result.boxes is None or len(result.boxes) == 0 or result.keypoints is None:
            predictions[case_id] = None
            continue
        confidences = result.boxes.conf.cpu().numpy()
        best = int(np.argmax(confidences))
        keypoints = result.keypoints.xy.cpu().numpy()
        if keypoints.ndim != 3 or keypoints.shape[1:] != (3, 2):
            raise ValueError(f"{case_id}: unexpected shape {keypoints.shape}")
        predictions[case_id] = {
            "coordinates": keypoints[best].astype(np.float32),
            "confidence": float(confidences[best]),
        }
    return predictions


def predict_mirrored(checkpoint, image_paths, device):
    """Mean keypoints of the most confident instance over the four mirrorings."""
    model = YOLO(str(checkpoint))
    predictions = {}
    for path in image_paths:
        image = np.asarray(Image.open(path).convert("L"))
        points, confidences = [], []
        for flip_x, flip_y in FLIPS:
            flipped = image[:: -1 if flip_y else 1, :: -1 if flip_x else 1]
            result = model.predict(
                source=np.ascontiguousarray(np.repeat(flipped[:, :, None], 3, 2)),
                imgsz=256,
                conf=0.001,
                iou=0.7,
                max_det=10,
                device=device,
                verbose=False,
            )[0]
            if result.boxes is None or len(result.boxes) == 0:
                continue
            confidence = result.boxes.conf.cpu().numpy()
            best = int(np.argmax(confidence))
            keypoints = result.keypoints.xy.cpu().numpy()[best].astype(np.float64)
            if flip_x:
                keypoints[:, 0] = image.shape[1] - 1 - keypoints[:, 0]
            if flip_y:
                keypoints[:, 1] = image.shape[0] - 1 - keypoints[:, 1]
            points.append(keypoints)
            confidences.append(float(confidence[best]))
        predictions[Path(path).stem] = (
            {
                "coordinates": np.mean(points, 0).astype(np.float32),
                "confidence": float(np.mean(confidences)),
            }
            if points
            else None
        )
    return predictions


def calculate_ratio(coords):
    """||Ar - H|| / ||Ar - PNS|| for coordinates ordered (Ar, H, PNS)."""
    ar, h, pns = coords
    arh = np.linalg.norm(ar - h)
    arpns = np.linalg.norm(ar - pns)
    if arh < 1e-6 or arpns < 1e-6:
        return None
    return float(arh / arpns)


def evaluate_case(gt, prediction):
    row = {"detected": int(prediction is not None)}
    for i, name in enumerate(LANDMARKS):
        row[f"gt_{name}_x"] = float(gt[i, 0])
        row[f"gt_{name}_y"] = float(gt[i, 1])
    if prediction is None:
        return row

    coords = prediction["coordinates"]
    errors = np.linalg.norm(coords - gt, axis=1)
    row["confidence"] = prediction["confidence"]
    for i, name in enumerate(LANDMARKS):
        row[f"pred_{name}_x"] = float(coords[i, 0])
        row[f"pred_{name}_y"] = float(coords[i, 1])
        row[f"error_{name}"] = float(errors[i])

    gt_ratio = calculate_ratio(gt.astype(np.float64))
    pred_ratio = calculate_ratio(coords.astype(np.float64))
    if gt_ratio is None or pred_ratio is None or gt_ratio < 1e-6:
        return row
    row.update(
        gt_ratio=gt_ratio,
        pred_ratio=pred_ratio,
        AN_MSE=(gt_ratio - pred_ratio) ** 2,
        AN_MAPE=abs(gt_ratio - pred_ratio) / abs(gt_ratio) * 100.0,
    )
    return row


def summarize(rows):
    """Fold means: errors over detected cases, ratio metrics where defined."""
    detected = [row for row in rows if row["detected"]]
    ratios = [row for row in detected if "AN_MSE" in row]
    if not ratios:
        raise RuntimeError("No evaluable predictions in this fold")
    summary = {
        f"MRE_{name}": float(np.mean([row[f"error_{name}"] for row in detected]))
        for name in LANDMARKS
    }
    for key in ("AN_MSE", "AN_MAPE"):
        summary[key] = float(np.mean([row[key] for row in ratios]))
    return summary


def across_folds(fold_summaries):
    result = {}
    for key in METRICS:
        values = [fold[key] for fold in fold_summaries]
        result[key] = {
            "mean": float(np.mean(values)),
            "sd_sample": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data_dir",
        type=Path,
        required=True,
        help="Output of baselines/adenet/prepare_data.py",
    )
    parser.add_argument(
        "--dataset_dir", type=Path, required=True, help="Output of prepare_data.py"
    )
    parser.add_argument(
        "--model_dir", type=Path, required=True, help="Output of train.py"
    )
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--device", default="0")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    all_rows, fold_summaries = [], []
    for fold in args.folds:
        dataset = args.dataset_dir / f"fold_{fold}"
        with open(dataset / "manifest.json") as f:
            val_ids = json.load(f)["val_ids"]
        checkpoint = (
            args.model_dir / f"fold{fold}_yolov8n_pose" / "weights" / CHECKPOINT
        )
        if not checkpoint.exists():
            raise FileNotFoundError(checkpoint)

        images = [str(dataset / "images/val" / f"{case}.png") for case in val_ids]
        predictions = predict_mirrored(checkpoint, images, args.device)
        rows = []
        for case_id in val_ids:
            gt = load_ground_truth(args.data_dir / "cases", case_id)
            rows.append(
                {
                    "case_id": case_id,
                    "fold": fold,
                    **evaluate_case(gt, predictions.get(case_id)),
                }
            )
        all_rows.extend(rows)
        fold_summaries.append({"fold": fold, **summarize(rows)})
        print(f"Evaluated fold {fold}")

    with open(args.output_dir / "yolov8_case_level_metrics.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CASE_FIELDS)
        writer.writeheader()
        writer.writerows(all_rows)

    across = across_folds(fold_summaries)
    summary_path = args.output_dir / "yolov8_summary.json"
    with open(summary_path, "w") as f:
        json.dump({"folds": fold_summaries, "across_fold_mean_sd": across}, f, indent=2)
    print(json.dumps(across, indent=2))
    print(f"Evaluation complete: {summary_path}")


if __name__ == "__main__":
    main()
