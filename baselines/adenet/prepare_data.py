"""Convert the prepared nnU-Net dataset into images and Gaussian heatmaps."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image

CONFIG = Path(__file__).resolve().parents[2] / "configs" / "dataset_config.json"
LANDMARKS = ("Ar", "H", "PNS")
IMAGE_SUFFIX = "_0000.png"
SIGMA = 3.0


def load_landmark_centres(mask, labels):
    centres = []
    for name in LANDMARKS:
        ys, xs = np.where(mask == labels[name])
        if len(xs) == 0:
            raise ValueError(f"Missing landmark {name}")
        centres.append(np.array([xs.mean(), ys.mean()], dtype=np.float32))
    return centres


def make_gaussian_heatmap(shape, centre, sigma=SIGMA):
    h, w = shape
    x0, y0 = centre
    yy, xx = np.mgrid[0:h, 0:w]
    heatmap = np.exp(-((xx - x0) ** 2 + (yy - y0) ** 2) / (2.0 * sigma**2))
    return heatmap.astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    config = json.loads(CONFIG.read_text())
    dataset = config["dataset_name"]
    size = config["image_size"]
    raw = Path(os.environ["nnUNet_raw"]) / dataset
    splits = Path(os.environ["nnUNet_preprocessed"]) / dataset / "splits_final.json"

    image_paths = sorted((raw / "imagesTr").glob(f"*{IMAGE_SUFFIX}"))
    if not image_paths:
        raise FileNotFoundError(f"No images found in {raw / 'imagesTr'}")

    cases_dir = args.output_dir / "cases"
    cases_dir.mkdir(parents=True, exist_ok=True)

    for image_path in image_paths:
        case_id = image_path.name.replace(IMAGE_SUFFIX, "")
        output_path = cases_dir / f"{case_id}.npz"
        if output_path.exists() and not args.overwrite:
            continue

        image = np.asarray(Image.open(image_path).convert("L"), dtype=np.float32)
        mask = np.asarray(Image.open(raw / "labelsTr" / f"{case_id}.png"))
        if image.shape != (size, size) or mask.shape != (size, size):
            raise ValueError(f"{case_id}: unexpected image or mask shape")

        centres = load_landmark_centres(mask, config["labels"])
        heatmaps = np.stack(
            [make_gaussian_heatmap(image.shape, centre) for centre in centres]
        )
        image = (image - image.mean()) / max(float(image.std()), 1e-6)

        np.savez_compressed(
            output_path,
            image=image.astype(np.float32),
            heatmaps=heatmaps.astype(np.float32),
            coordinates=np.stack(centres).astype(np.float32),
        )

    (args.output_dir / "splits_final.json").write_text(splits.read_text())
    print(f"AdeNet data written to {args.output_dir}")


if __name__ == "__main__":
    main()
