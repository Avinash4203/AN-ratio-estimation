"""Train YOLOv8n-pose from COCO-pretrained weights on one or more folds."""

import argparse
import shutil
from pathlib import Path

import numpy as np
from ultralytics import YOLO

import strong_trainer
from evaluate import CHECKPOINT, predict

PRETRAINED = "yolov8n-pose.pt"


def select_by_mre(dataset, device):
    """Callback that keeps the epoch with the lowest validation radial error.

    The label box covers the whole image, so the Ultralytics mAP saturates and
    cannot rank checkpoints by landmark accuracy.
    """
    images = sorted((dataset / "images/val").glob("*.png"))
    targets = {}
    for image in images:
        label = (dataset / "labels/val" / f"{image.stem}.txt").read_text().split()
        points = np.array(label[5:], dtype=np.float64).reshape(3, 3)[:, :2]
        targets[image.stem] = points * 256.0
    best = [float("inf")]

    def on_model_save(trainer):
        predictions = predict(trainer.last, [str(image) for image in images], device)
        if any(predictions[case] is None for case in targets):
            return
        errors = [
            np.linalg.norm(predictions[case]["coordinates"] - points, axis=1)
            for case, points in targets.items()
        ]
        mre = float(np.mean(errors))
        print(f"Epoch {trainer.epoch + 1}: validation MRE {mre:.3f} px", flush=True)
        if mre < best[0]:
            best[0] = mre
            shutil.copy2(trainer.last, trainer.wdir / CHECKPOINT)

    return on_model_save


def train_fold(fold, args):
    data = args.dataset_dir / f"fold_{fold}" / "data.yaml"
    if not data.exists():
        raise FileNotFoundError(data)

    model = YOLO(args.weights)
    model.add_callback("on_model_save", select_by_mre(data.parent, args.device))
    strong_trainer.CASES = str(args.data_dir.resolve() / "cases")
    model.train(
        trainer=strong_trainer.StrongPoseTrainer,
        data=str(data.resolve()),
        epochs=args.epochs,
        imgsz=256,
        batch=16,
        device=args.device,
        workers=8,
        optimizer="AdamW",
        lr0=0.001,
        lrf=0.01,
        weight_decay=0.0005,
        warmup_epochs=3,
        cos_lr=True,
        seed=42,
        deterministic=True,
        degrees=0.0,
        translate=0.0,
        scale=0.0,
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
        patience=0,
        amp=True,
        cache=False,
        close_mosaic=0,
        plots=False,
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
    parser.add_argument("--data_dir", type=Path, required=True)
    parser.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--weights", default=PRETRAINED)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--device", default="0")
    args = parser.parse_args()

    for fold in args.folds:
        train_fold(fold, args)


if __name__ == "__main__":
    main()
