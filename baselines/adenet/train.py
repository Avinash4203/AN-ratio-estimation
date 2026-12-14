"""Train AdeNet on one fold or all five folds."""

import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from model import AdeNet

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from strongaug import SAMPLES_PER_EPOCH, augment, heatmaps as make_heatmaps, worker_init  # noqa: E402


class AirwayDataset(Dataset):
    def __init__(self, case_dir, case_ids, augment=False):
        self.case_dir = case_dir
        self.case_ids = list(case_ids)
        self.augment = augment

    def __len__(self):
        return SAMPLES_PER_EPOCH if self.augment else len(self.case_ids)

    def __getitem__(self, index):
        case_id = self.case_ids[index % len(self.case_ids)]
        with np.load(self.case_dir / f"{case_id}.npz") as data:
            image = data["image"].copy()
            heatmaps = data["heatmaps"].copy()
            coordinates = data["coordinates"].copy()
        image = torch.from_numpy(image).float().unsqueeze(0)
        heatmaps = torch.from_numpy(heatmaps).float()
        coordinates = torch.from_numpy(coordinates).float()
        if self.augment:
            image, coordinates = augment(image, coordinates)
            heatmaps = make_heatmaps(coordinates)
        return image, heatmaps, coordinates


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def spatial_cross_entropy(logits, target):
    B, C, H, W = logits.shape
    logits = logits.reshape(B, C, -1)
    target = target.reshape(B, C, -1)
    target = target / target.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    log_prob = F.log_softmax(logits, dim=-1)
    return -(target * log_prob).sum(dim=-1).mean()


def decode_softargmax(logits):
    B, C, H, W = logits.shape
    probs = F.softmax(logits.reshape(B, C, -1), dim=-1)
    ys, xs = torch.meshgrid(
        torch.arange(H, device=logits.device, dtype=logits.dtype),
        torch.arange(W, device=logits.device, dtype=logits.dtype),
        indexing="ij",
    )
    x = (probs * xs.reshape(1, 1, -1)).sum(dim=-1)
    y = (probs * ys.reshape(1, 1, -1)).sum(dim=-1)
    return torch.stack([x, y], dim=-1)


def decode_argmax(logits):
    B, C, H, W = logits.shape
    indices = logits.reshape(B, C, -1).argmax(dim=-1)
    x = indices % W
    y = indices // W
    return torch.stack([x, y], dim=-1).float()


def run_epoch(model, loader, optimizer, device, scaler, training):
    model.train(training)

    total_loss = 0.0
    total_samples = 0
    soft_errors = np.zeros(3, dtype=np.float64)
    argmax_errors = np.zeros(3, dtype=np.float64)

    context = torch.enable_grad() if training else torch.no_grad()

    with context:
        for images, heatmaps, coordinates in loader:
            images = images.to(device, non_blocking=True)
            heatmaps = heatmaps.to(device, non_blocking=True)
            coordinates = coordinates.to(device, non_blocking=True)

            if training:
                optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=(device.type == "cuda"),
            ):
                logits = model(images)
                loss = spatial_cross_entropy(logits, heatmaps)

            if training:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()

            with torch.no_grad():
                logits = logits.float()
                soft_dist = torch.linalg.vector_norm(
                    decode_softargmax(logits) - coordinates, dim=-1
                )
                argmax_dist = torch.linalg.vector_norm(
                    decode_argmax(logits) - coordinates, dim=-1
                )

            batch_size = images.shape[0]
            total_samples += batch_size
            total_loss += loss.item() * batch_size
            soft_errors += soft_dist.sum(dim=0).cpu().numpy()
            argmax_errors += argmax_dist.sum(dim=0).cpu().numpy()

    soft_errors /= total_samples
    argmax_errors /= total_samples

    return {
        "loss": total_loss / total_samples,
        "soft_ar": float(soft_errors[0]),
        "soft_h": float(soft_errors[1]),
        "soft_pns": float(soft_errors[2]),
        "soft_combined": float(soft_errors.mean()),
        "argmax_ar": float(argmax_errors[0]),
        "argmax_h": float(argmax_errors[1]),
        "argmax_pns": float(argmax_errors[2]),
        "argmax_combined": float(argmax_errors.mean()),
    }


def train_fold(fold_id, args, device):
    set_seed(args.seed)

    with open(args.data_dir / "splits_final.json") as f:
        folds = json.load(f)
    if fold_id < 0 or fold_id >= len(folds):
        raise ValueError(f"Invalid fold: {fold_id}")

    loaders = {
        split: DataLoader(
            AirwayDataset(
                args.data_dir / "cases",
                folds[fold_id][split],
                augment=(split == "train"),
            ),
            batch_size=args.batch_size,
            shuffle=(split == "train"),
            num_workers=args.workers,
            pin_memory=(device.type == "cuda"),
            persistent_workers=(args.workers > 0),
            worker_init_fn=worker_init,
        )
        for split in ("train", "val")
    }

    model = AdeNet().to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=10
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    fold_dir = args.output_dir / f"fold_{fold_id}"
    fold_dir.mkdir(parents=True, exist_ok=True)

    best_soft = float("inf")
    best_argmax = float("inf")
    best_soft_epoch = 0
    best_argmax_epoch = 0
    epochs_without_improvement = 0
    history = []
    first_epoch = 1
    last = fold_dir / "last.pth"
    if last.exists():
        state = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(state["model_state_dict"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        best_soft, best_argmax, best_soft_epoch, best_argmax_epoch, epochs_without_improvement = state["best"]
        history = state["history"]
        first_epoch = state["epoch"] + 1
        torch.manual_seed(args.seed + first_epoch)
        print(f"Resuming fold {fold_id} at epoch {first_epoch}", flush=True)

    for epoch in range(first_epoch, args.epochs + 1):
        start = time.time()
        train_metrics = run_epoch(
            model, loaders["train"], optimizer, device, scaler, True
        )
        val_metrics = run_epoch(model, loaders["val"], optimizer, device, scaler, False)
        scheduler.step(val_metrics["loss"])

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_metrics["loss"],
                "val_loss": val_metrics["loss"],
                **{k: v for k, v in val_metrics.items() if k != "loss"},
                "learning_rate": optimizer.param_groups[0]["lr"],
                "epoch_seconds": time.time() - start,
            }
        )
        with open(fold_dir / "history.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(history[0]))
            writer.writeheader()
            writer.writerows(history)

        print(
            f"Fold {fold_id} | Epoch {epoch:03d}/{args.epochs} | "
            f"Train loss {train_metrics['loss']:.5f} | "
            f"Val loss {val_metrics['loss']:.5f} | "
            f"Val MRE {val_metrics['soft_combined']:.3f} px",
            flush=True,
        )

        checkpoint = {
            "fold": fold_id,
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "val_loss": val_metrics["loss"],
            "val_metrics": val_metrics,
            "landmark_order": ["Ar", "H", "PNS"],
            "seed": args.seed,
        }
        soft_improved = val_metrics["soft_combined"] < best_soft
        argmax_improved = val_metrics["argmax_combined"] < best_argmax

        if soft_improved:
            best_soft = val_metrics["soft_combined"]
            best_soft_epoch = epoch
            torch.save(checkpoint, fold_dir / "best_softargmax.pth")

        if argmax_improved:
            best_argmax = val_metrics["argmax_combined"]
            best_argmax_epoch = epoch
            torch.save(checkpoint, fold_dir / "best_argmax.pth")

        if soft_improved or argmax_improved:
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        state = dict(checkpoint, scheduler=scheduler.state_dict(), scaler=scaler.state_dict(),
                     best=(best_soft, best_argmax, best_soft_epoch, best_argmax_epoch, epochs_without_improvement),
                     history=history)
        torch.save(state, fold_dir / "last.tmp")
        (fold_dir / "last.tmp").replace(fold_dir / "last.pth")

        if epochs_without_improvement >= args.patience:
            print(f"Early stopping at epoch {epoch}.")
            break

    summary = {
        "fold": fold_id,
        "best_softargmax_epoch": best_soft_epoch,
        "best_softargmax_combined_mre": best_soft,
        "best_argmax_epoch": best_argmax_epoch,
        "best_argmax_combined_mre": best_argmax,
        "landmark_order": ["Ar", "H", "PNS"],
    }
    with open(fold_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data_dir", type=Path, required=True, help="Output of prepare_data.py"
    )
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--all-folds", action="store_true")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for fold_id in range(5) if args.all_folds else [args.fold]:
        train_fold(fold_id, args, device)


if __name__ == "__main__":
    main()
