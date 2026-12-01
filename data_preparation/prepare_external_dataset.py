"""Prepare the CEPHA29 (Aariz) validation split for external evaluation."""

import argparse
import csv
import json
from pathlib import Path

import cv2
from PIL import Image

from prepare_dataset import CONFIG, read_image, write_image

ANNOTATION_SUBDIR = Path("Annotations/Cephalometric Landmarks/Senior Orthodontists")
# "Ar" is Articulare. CEPHA29 also defines "A" (A-point), which is not used.
EXTERNAL_LANDMARKS = ("Ar", "PNS")


def load_reference(path):
    with open(path) as f:
        landmarks = json.load(f)["landmarks"]
    return {item["symbol"]: item["value"] for item in landmarks}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--split_dir", type=Path, required=True, help="CEPHA29 'valid' directory"
    )
    parser.add_argument("--output_dir", type=Path, required=True)
    args = parser.parse_args()

    size = json.loads(CONFIG.read_text())["image_size"]
    images_dir = args.output_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    images = {path.stem: path for path in (args.split_dir / "Cephalograms").iterdir()}
    annotations = sorted((args.split_dir / ANNOTATION_SUBDIR).glob("*.json"))
    if not annotations:
        raise RuntimeError(f"No annotations found under {args.split_dir}")

    rows = []
    for annotation in annotations:
        case_id = annotation.stem
        if case_id not in images:
            raise FileNotFoundError(f"No image found for annotation {case_id}")
        path = images[case_id]
        reference = load_reference(annotation)
        with Image.open(path) as image:
            width, height = image.size
        row = {"case_id": case_id, "width": width, "height": height}
        for name in EXTERNAL_LANDMARKS:
            row[f"{name}_x"] = reference[name]["x"]
            row[f"{name}_y"] = reference[name]["y"]
        resized = cv2.resize(read_image(path), (size, size))
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        write_image(gray, images_dir / f"{case_id}_0000.png")
        rows.append(row)

    reference_path = args.output_dir / "reference.csv"
    with open(reference_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"External dataset written to {args.output_dir}")


if __name__ == "__main__":
    main()
