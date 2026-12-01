"""Train YOLOv8n-pose from COCO-pretrained weights on one or more folds."""

import argparse
from pathlib import Path

from ultralytics import YOLO

PRETRAINED = "yolov8n-pose.pt"


def train_fold(fold, args):
    data = args.dataset_dir / f"fold_{fold}" / "data.yaml"
    if not data.exists():
        raise FileNotFoundError(data)

    model = YOLO(args.weights)
    model.train(
        data=str(data.resolve()),
        epochs=args.epochs,
        imgsz=256,
        batch=16,
        device=args.device,
        workers=4,
        optimizer="AdamW",
        lr0=0.001,
        lrf=0.01,
        weight_decay=0.0005,
        warmup_epochs=3,
        cos_lr=True,
        seed=42,
        deterministic=True,
        degrees=5.0,
        translate=0.05,
        scale=0.15,
        shear=0.0,
        perspective=0.0,
        fliplr=0.0,
        flipud=0.0,
        mosaic=0.0,
        mixup=0.0,
        copy_paste=0.0,
        hsv_h=0.0,
        hsv_s=0.0,
        hsv_v=0.0,
        erasing=0.0,
        patience=30,
        amp=True,
        cache=False,
        close_mosaic=0,
        plots=True,
        save=True,
        save_period=25,
        project=str(args.output_dir.resolve()),
        name=f"fold{fold}_yolov8n_pose",
        exist_ok=False,
        verbose=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset_dir", type=Path, required=True, help="Output of prepare_data.py"
    )
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--weights", default=PRETRAINED)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--device", default="0")
    args = parser.parse_args()

    for fold in args.folds:
        train_fold(fold, args)


if __name__ == "__main__":
    main()
