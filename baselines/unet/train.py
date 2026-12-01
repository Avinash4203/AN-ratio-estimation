"""Five-fold training of the U-Net comparison model."""

import argparse
import json
import os
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from dataset import CONFIG, LandmarkMaskDataset, fold_file_names
from metrics import evaluate_model
from model import DiceBCELoss, UNet

BATCH_SIZE = 16
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 0.01
EPOCHS = 120
MINIMUM_LEARNING_RATE = 1e-6
CHECKPOINT = "best_unet.pth"


def make_loader(args, file_names, augment, shuffle):
    dataset = LandmarkMaskDataset(args.images, args.annotations, file_names, augment)
    return DataLoader(
        dataset, BATCH_SIZE, shuffle=shuffle, num_workers=2, pin_memory=True
    )


def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total, batches = 0.0, 0
    for batch in loader:
        optimizer.zero_grad()
        logits = model(batch["image"].to(device))
        loss = criterion(logits, batch["masks"].to(device))
        if not torch.isfinite(loss):
            print("Skipping a batch with a non-finite loss")
            continue
        loss.backward()
        optimizer.step()
        total += loss.item()
        batches += 1
    return total / max(batches, 1)


def train_fold(args, fold, splits_path, mapping_path):
    train_files, val_files = fold_file_names(splits_path, mapping_path, fold)
    train_loader = make_loader(args, train_files, args.augmentation, True)
    val_loader = make_loader(args, val_files, False, False)

    device = torch.device(args.device)
    model = UNet().to(device)
    criterion = DiceBCELoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=MINIMUM_LEARNING_RATE
    )

    fold_dir = args.output_dir / f"fold_{fold}"
    fold_dir.mkdir(parents=True, exist_ok=True)
    best = float("inf")
    for epoch in range(args.epochs):
        loss = train_epoch(model, train_loader, criterion, optimizer, device)
        results = evaluate_model(model, val_loader, device)
        message = (
            f"Fold {fold} epoch {epoch + 1}/{args.epochs}: train loss {loss:.6f}, "
            f"AN-MSE {results['AN_MSE']:.6f}, AN-MAPE {results['AN_MAPE']:.2f}%"
        )
        if results["AN_MAPE"] < best:
            best = results["AN_MAPE"]
            torch.save(model.state_dict(), fold_dir / CHECKPOINT)
            message += " (saved)"
        print(message, flush=True)
        scheduler.step()


def add_data_arguments(parser):
    parser.add_argument("--images", type=Path, required=True, help="Folder of .jpg")
    parser.add_argument("--annotations", type=Path, required=True, help="COCO JSON")
    for name in ("raw", "preprocessed"):
        parser.add_argument(
            f"--{name}_root",
            type=Path,
            default=os.environ.get(f"nnUNet_{name}"),
            required=f"nnUNet_{name}" not in os.environ,
        )
    parser.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--device", default="cuda")


def split_paths(args):
    """Fold definitions written by data_preparation/prepare_dataset.py."""
    dataset = json.loads(CONFIG.read_text())["dataset_name"]
    return (
        args.preprocessed_root / dataset / "splits_final.json",
        args.raw_root / dataset / "filename_to_case.json",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_arguments(parser)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument(
        "--augmentation", action=argparse.BooleanOptionalAction, required=True
    )
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    args = parser.parse_args()

    splits_path, mapping_path = split_paths(args)
    for fold in args.folds:
        train_fold(args, fold, splits_path, mapping_path)
    print(f"Training complete: {args.output_dir}")


if __name__ == "__main__":
    main()
