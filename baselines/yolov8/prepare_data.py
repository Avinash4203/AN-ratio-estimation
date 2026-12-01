"""Convert the AdeNet-prepared cases into Ultralytics pose datasets, one per fold."""

import argparse
import json
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

IMAGE_SIZE = 256
LANDMARK_NAMES = ["Ar", "H", "PNS"]


def load_case(case_dir, case_id):
    with np.load(case_dir / f"{case_id}.npz") as data:
        image = data["image"].astype(np.float32)
        coordinates = data["coordinates"].astype(np.float32)

    if image.shape != (IMAGE_SIZE, IMAGE_SIZE) or coordinates.shape != (3, 2):
        raise ValueError(f"{case_id}: unexpected image or coordinate shape")
    if not (np.isfinite(image).all() and np.isfinite(coordinates).all()):
        raise ValueError(f"{case_id}: non-finite values")
    if not (np.all(coordinates >= 0) and np.all(coordinates < IMAGE_SIZE)):
        raise ValueError(f"{case_id}: coordinates out of bounds")
    return image, coordinates


def convert_case(case_dir, case_id, split, output_dir):
    image, coordinates = load_case(case_dir, case_id)

    clipped = np.clip(image, -3.0, 3.0)
    gray = np.rint((clipped + 3.0) / 6.0 * 255.0).astype(np.uint8)
    rgb = np.repeat(gray[:, :, None], 3, axis=2)
    Image.fromarray(rgb).save(output_dir / "images" / split / f"{case_id}.png")

    fields = ["0", "0.5", "0.5", "1.0", "1.0"]
    for x, y in coordinates / float(IMAGE_SIZE):
        fields.extend([f"{x:.6f}", f"{y:.6f}", "2"])
    label_path = output_dir / "labels" / split / f"{case_id}.txt"
    label_path.write_text(" ".join(fields) + "\n")


def prepare_fold(case_dir, fold, fold_id, output_dir):
    if set(fold["train"]) & set(fold["val"]):
        raise ValueError(f"Fold {fold_id}: training and validation overlap")
    if output_dir.exists():
        raise FileExistsError(f"{output_dir} already exists")

    for split in ("train", "val"):
        (output_dir / "images" / split).mkdir(parents=True)
        (output_dir / "labels" / split).mkdir(parents=True)
        for case_id in fold[split]:
            convert_case(case_dir, case_id, split, output_dir)

    config = {
        "path": str(output_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "kpt_shape": [3, 3],
        "flip_idx": [0, 1, 2],
        "names": {0: "cephalogram"},
    }
    with open(output_dir / "data.yaml", "w") as f:
        yaml.safe_dump(config, f, sort_keys=False)

    manifest = {
        "fold": fold_id,
        "train_ids": fold["train"],
        "val_ids": fold["val"],
        "landmark_order": LANDMARK_NAMES,
    }
    with open(output_dir / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data_dir",
        type=Path,
        required=True,
        help="Output of baselines/adenet/prepare_data.py",
    )
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    args = parser.parse_args()

    with open(args.data_dir / "splits_final.json") as f:
        folds = json.load(f)

    for fold_id in args.folds:
        prepare_fold(
            args.data_dir / "cases",
            folds[fold_id],
            fold_id,
            args.output_dir / f"fold_{fold_id}",
        )
        print(f"Prepared fold {fold_id}")


if __name__ == "__main__":
    main()
