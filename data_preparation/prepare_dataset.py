"""Build the nnU-Net dataset and the five-fold split from the study annotations."""

import argparse
import json
import os
import shutil
from pathlib import Path

import cv2
import numpy as np
from sklearn.model_selection import KFold

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "dataset_config.json"


def write_json(data, path):
    with open(path, "w") as f:
        json.dump(data, f, indent=4)


def read_image(path):
    image = cv2.imread(str(path))
    if image is None:
        raise RuntimeError(f"Could not read image: {path}")
    return image


def write_image(image, path):
    if not cv2.imwrite(str(path), image):
        raise RuntimeError(f"Could not write: {path}")


def convert_images(image_paths, case_ids, output_dir, size):
    for path in image_paths:
        image = cv2.resize(read_image(path), (size, size))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        write_image(image, output_dir / f"{case_ids[path.name]}_0000.png")


def draw_labels(coco, case_ids, output_dir, config):
    """Draw each annotated landmark as a filled disc in the resized image frame."""
    size = config["image_size"]
    class_ids = {
        source: config["labels"][name]
        for name, source in config["annotation_categories"].items()
        if name in config["labels"]
    }
    categories = {c["id"]: c["name"] for c in coco["categories"]}
    filenames = {image["id"]: image["file_name"] for image in coco["images"]}
    images = {image["file_name"]: image for image in coco["images"]}
    annotations = {}
    for annotation in coco["annotations"]:
        file_name = filenames.get(annotation["image_id"])
        if file_name is not None:
            annotations.setdefault(file_name, []).append(annotation)

    for file_name, case_id in case_ids.items():
        if file_name not in images:
            continue
        width, height = images[file_name]["width"], images[file_name]["height"]
        mask = np.zeros((size, size), dtype=np.uint8)
        for annotation in annotations.get(file_name, []):
            class_id = class_ids.get(categories[annotation["category_id"]])
            keypoints = annotation.get("keypoints", [])
            if class_id is None or len(keypoints) < 2:
                continue
            x = max(0, min(size - 1, int(keypoints[0] * size / width)))
            y = max(0, min(size - 1, int(keypoints[1] * size / height)))
            cv2.circle(mask, (x, y), config["mask_radius"], class_id, -1)
        write_image(mask, output_dir / f"{case_id}.png")


def remove_incomplete_cases(images_dir, labels_dir, required_labels):
    """Drop cases whose label map lacks any of the three landmarks."""
    removed = []
    for label_path in sorted(labels_dir.glob("*.png")):
        mask = cv2.imread(str(label_path), 0)
        if mask is None:
            raise RuntimeError(f"Could not read label: {label_path}")
        if not required_labels.issubset(np.unique(mask).tolist()):
            removed.append(label_path.stem)
            label_path.unlink()
            (images_dir / f"{label_path.stem}_0000.png").unlink(missing_ok=True)
    return removed


def make_splits(case_ids, folds, random_state):
    cases = np.array(case_ids)
    kfold = KFold(n_splits=folds, shuffle=True, random_state=random_state)
    return [
        {
            "train": sorted(cases[train].tolist()),
            "val": sorted(cases[val].tolist()),
        }
        for train, val in kfold.split(cases)
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True, help="Folder of .jpg")
    parser.add_argument("--annotations", type=Path, required=True, help="COCO JSON")
    parser.add_argument(
        "--overwrite", action="store_true", help="Replace an existing prepared dataset"
    )
    args = parser.parse_args()

    config = json.loads(CONFIG.read_text())
    dataset = config["dataset_name"]
    dataset_dir = Path(os.environ["nnUNet_raw"]) / dataset
    images_dir = dataset_dir / "imagesTr"
    labels_dir = dataset_dir / "labelsTr"
    preprocessed_dir = Path(os.environ["nnUNet_preprocessed"]) / dataset

    image_paths = sorted(
        p for p in args.images.iterdir() if p.is_file() and p.suffix.lower() == ".jpg"
    )
    if not image_paths:
        raise RuntimeError(f"No .jpg images found in {args.images}")
    coco = json.loads(args.annotations.read_text())

    for directory in (images_dir, labels_dir):
        if directory.exists():
            if not args.overwrite:
                raise FileExistsError(f"{directory} exists; pass --overwrite")
            shutil.rmtree(directory)
        directory.mkdir(parents=True)

    # Case identifiers follow the sorted filename order, before any exclusion.
    case_ids = {path.name: f"case_{i:04d}" for i, path in enumerate(image_paths)}
    write_json(case_ids, dataset_dir / "filename_to_case.json")
    convert_images(image_paths, case_ids, images_dir, config["image_size"])
    draw_labels(coco, case_ids, labels_dir, config)

    required = {value for name, value in config["labels"].items() if value > 0}
    removed = remove_incomplete_cases(images_dir, labels_dir, required)
    write_json(removed, dataset_dir / "excluded_cases.json")

    cases = sorted(path.stem for path in labels_dir.glob("*.png"))
    cv = config["cross_validation"]
    if len(cases) < cv["folds"]:
        raise RuntimeError("Not enough complete cases for cross-validation")

    write_json(
        {
            "channel_names": {"0": "grayscale"},
            "labels": config["labels"],
            "numTraining": len(cases),
            "file_ending": ".png",
        },
        dataset_dir / "dataset.json",
    )
    preprocessed_dir.mkdir(parents=True, exist_ok=True)
    splits_path = preprocessed_dir / "splits_final.json"
    write_json(make_splits(cases, cv["folds"], cv["random_state"]), splits_path)
    print(f"Dataset written to {dataset_dir}")
    print(f"Splits written to {splits_path}")


if __name__ == "__main__":
    main()
