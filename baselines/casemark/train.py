"""Train CASEMark on one fold or all five folds."""

import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from dataset import LANDMARK_NAMES, CASEMarkDataset
from model import CASEMark


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def decode_spatial_softmax(heatmaps):
    """Map B,C,H,W raw heatmaps to B,C,2 (x, y) spatial-softmax coordinates."""
    B, C, H, W = heatmaps.shape
    probabilities = torch.softmax(heatmaps.float().reshape(B, C, -1), dim=-1)
    ys, xs = torch.meshgrid(
        torch.arange(H, device=heatmaps.device, dtype=torch.float32),
        torch.arange(W, device=heatmaps.device, dtype=torch.float32),
        indexing="ij",
    )
    x = (probabilities * xs.reshape(1, 1, -1)).sum(dim=-1)
    y = (probabilities * ys.reshape(1, 1, -1)).sum(dim=-1)
    return torch.stack([x, y], dim=-1)


def decode_argmax(heatmaps):
    B, C, H, W = heatmaps.shape
    indices = heatmaps.reshape(B, C, -1).argmax(dim=-1)
    x = indices % W
    y = indices // W
    return torch.stack([x, y], dim=-1).float()


def prepare_targets(heatmaps):
    """Full-resolution target and an area-downsampled 64 x 64 auxiliary target."""
    auxiliary = F.interpolate(heatmaps, size=(64, 64), mode="area")
    return heatmaps, auxiliary


def summed_errors(predictions, coordinates):
    distances = torch.linalg.vector_norm(
        predictions.float() - coordinates.float(), dim=-1
    )
    return distances.sum(dim=0).detach().cpu().numpy()


def run_epoch(model, loader, optimizer, scaler, device, training):
    model.train(training)

    total_loss = 0.0
    total_main_loss = 0.0
    total_aux_loss = 0.0
    total_samples = 0
    soft_errors = np.zeros(3, dtype=np.float64)
    argmax_errors = np.zeros(3, dtype=np.float64)

    context = torch.enable_grad() if training else torch.no_grad()

    with context:
        for batch in loader:
            images = batch["image"].to(device, non_blocking=True)
            heatmaps = batch["heatmaps"].to(device, non_blocking=True)
            coordinates = batch["coordinates"].to(device, non_blocking=True)
            target_main, target_aux = prepare_targets(heatmaps)

            if training:
                optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=(device.type == "cuda"),
            ):
                outputs = model(images)
                main_loss = F.mse_loss(outputs["main"].float(), target_main.float())
                aux_loss = F.mse_loss(outputs["aux"].float(), target_aux.float())
                loss = main_loss + 3.0 * aux_loss

            if training:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()

            with torch.no_grad():
                soft_errors += summed_errors(
                    decode_spatial_softmax(outputs["main"]), coordinates
                )
                argmax_errors += summed_errors(
                    decode_argmax(outputs["main"]), coordinates
                )

            batch_size = images.shape[0]
            total_samples += batch_size
            total_loss += loss.item() * batch_size
            total_main_loss += main_loss.item() * batch_size
            total_aux_loss += aux_loss.item() * batch_size

    if total_samples == 0:
        raise RuntimeError("Empty data loader.")

    soft_errors /= total_samples
    argmax_errors /= total_samples

    metrics = {
        "loss": total_loss / total_samples,
        "main_loss": total_main_loss / total_samples,
        "aux_loss": total_aux_loss / total_samples,
    }
    for prefix, errors in (
        ("spatial_softmax", soft_errors),
        ("argmax", argmax_errors),
    ):
        for index, name in enumerate(LANDMARK_NAMES):
            metrics[f"{prefix}_{name}"] = float(errors[index])
        metrics[f"{prefix}_combined"] = float(errors.mean())
    return metrics


def train_fold(fold_id, args, device):
    set_seed(args.seed)

    with open(args.data_dir / "splits_final.json") as f:
        folds = json.load(f)
    if not 0 <= fold_id < len(folds):
        raise ValueError(f"Invalid fold: {fold_id}")

    loaders = {
        split: DataLoader(
            CASEMarkDataset(args.data_dir / "cases", folds[fold_id][split]),
            batch_size=args.batch_size,
            shuffle=(split == "train"),
            num_workers=args.workers,
            pin_memory=(device.type == "cuda"),
            persistent_workers=(args.workers > 0),
        )
        for split in ("train", "val")
    }

    model = CASEMark(in_channels=1, num_landmarks=3).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=10
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    fold_dir = args.output_dir / f"fold_{fold_id}"
    fold_dir.mkdir(parents=True, exist_ok=True)
    training_config = {
        key: value
        for key, value in vars(args).items()
        if key not in ("data_dir", "output_dir")
    }

    best_spatial_softmax = float("inf")
    best_argmax = float("inf")
    best_spatial_softmax_epoch = 0
    best_argmax_epoch = 0
    epochs_without_improvement = 0
    history = []

    for epoch in range(1, args.epochs + 1):
        start = time.time()
        train_metrics = run_epoch(
            model, loaders["train"], optimizer, scaler, device, training=True
        )
        val_metrics = run_epoch(
            model, loaders["val"], optimizer, scaler, device, training=False
        )
        scheduler.step(val_metrics["loss"])

        row = {"epoch": epoch}
        for prefix, metrics in (("train", train_metrics), ("val", val_metrics)):
            for key in ("loss", "main_loss", "aux_loss"):
                row[f"{prefix}_{key}"] = metrics[key]
        row.update(
            {k: v for k, v in val_metrics.items() if k.startswith(("spatial", "arg"))}
        )
        row["learning_rate"] = optimizer.param_groups[0]["lr"]
        row["epoch_seconds"] = time.time() - start
        history.append(row)
        with open(fold_dir / "history.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row))
            writer.writeheader()
            writer.writerows(history)

        print(
            f"Fold {fold_id} | Epoch {epoch:03d}/{args.epochs} | "
            f"Train loss {train_metrics['loss']:.6f} | "
            f"Val loss {val_metrics['loss']:.6f} | "
            f"Val MRE spatial-softmax "
            f"{val_metrics['spatial_softmax_combined']:.3f} px, "
            f"argmax {val_metrics['argmax_combined']:.3f} px"
        )

        checkpoint = {
            "fold": fold_id,
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "val_metrics": val_metrics,
            "landmark_order": LANDMARK_NAMES,
            "seed": args.seed,
            "model_config": {
                "channels": [32, 64, 128, 256, 512],
                "heads": [2, 4, 8, 8, 16],
                "window_size": 4,
                "cast_depth": 2,
            },
            "training_config": training_config,
        }
        torch.save(checkpoint, fold_dir / "last.pth")

        spatial_softmax_improved = (
            val_metrics["spatial_softmax_combined"] < best_spatial_softmax
        )
        argmax_improved = val_metrics["argmax_combined"] < best_argmax

        if spatial_softmax_improved:
            best_spatial_softmax = val_metrics["spatial_softmax_combined"]
            best_spatial_softmax_epoch = epoch
            torch.save(checkpoint, fold_dir / "best_spatial_softmax.pth")

        if argmax_improved:
            best_argmax = val_metrics["argmax_combined"]
            best_argmax_epoch = epoch
            torch.save(checkpoint, fold_dir / "best_argmax.pth")
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= args.patience:
            print(f"Early stopping at epoch {epoch}.")
            break

    summary = {
        "fold": fold_id,
        "landmark_order": LANDMARK_NAMES,
        "best_spatial_softmax_epoch": best_spatial_softmax_epoch,
        "best_spatial_softmax_combined_mre": best_spatial_softmax,
        "best_argmax_epoch": best_argmax_epoch,
        "best_argmax_combined_mre": best_argmax,
        "training_config": training_config,
    }
    with open(fold_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data_dir",
        type=Path,
        required=True,
        help="Output of baselines/adenet/prepare_data.py",
    )
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--all-folds", action="store_true")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for fold_id in range(5) if args.all_folds else [args.fold]:
        train_fold(fold_id, args, device)


if __name__ == "__main__":
    main()
