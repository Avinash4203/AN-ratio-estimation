"""Landmark decoding, radial error and three-landmark AN ratio errors."""

import cv2
import numpy as np
import torch

from dataset import KEYPOINT_NAMES

THRESHOLD = 0.5


def decode_coordinates(logits, threshold=THRESHOLD):
    """Centroid of the largest thresholded region, or the most probable pixel."""
    probabilities = torch.sigmoid(logits).detach().cpu().numpy()
    coordinates = torch.ones(
        (*probabilities.shape[:2], 2), device=logits.device, dtype=torch.float32
    )
    for b, sample in enumerate(probabilities):
        for k, probability in enumerate(sample):
            mask = (probability >= threshold).astype(np.uint8)
            if mask.sum() > 0:
                _, _, stats, centroids = cv2.connectedComponentsWithStats(
                    mask, connectivity=8
                )
                largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
                x, y = centroids[largest]
            else:
                width = probability.shape[1]
                index = np.argmax(probability)
                x, y = index % width, index // width
            coordinates[b, k, 0] = float(x)
            coordinates[b, k, 1] = float(y)
    return coordinates


def an_ratio(coordinates, epsilon=1e-9):
    """||Ar - H|| / ||Ar - PNS|| per sample; NaN where it is undefined."""
    ar, h, pns = coordinates.unbind(dim=1)
    visible = (ar[:, 0] >= 0) & (h[:, 0] >= 0) & (pns[:, 0] >= 0)
    ar_h = torch.sqrt(torch.sum((ar - h) ** 2, dim=-1))
    ar_pns = torch.sqrt(torch.sum((ar - pns) ** 2, dim=-1))
    undefined = torch.full_like(ar_h, float("nan"))
    return torch.where(
        visible & (ar_pns > epsilon), ar_h / (ar_pns + epsilon), undefined
    )


@torch.no_grad()
def evaluate_model(model, loader, device):
    """Radial errors and squared ratio errors are averaged over samples.

    AN-MAPE is the mean of the per-batch means.
    """
    model.eval()
    radial = {name: [] for name in KEYPOINT_NAMES}
    squared, percentage = [], []

    for batch in loader:
        targets = batch["target_coords"].to(device)
        predictions = decode_coordinates(model(batch["image"].to(device)))

        visible = (targets[..., 0] >= 0) & (targets[..., 1] >= 0)
        errors = torch.sqrt(torch.sum((predictions - targets) ** 2, dim=-1))
        for k, name in enumerate(KEYPOINT_NAMES):
            radial[name].append(errors[visible[:, k], k].cpu())

        predicted, target = an_ratio(predictions.cpu()), an_ratio(targets.cpu())
        valid = ~torch.isnan(predicted) & ~torch.isnan(target)
        squared.append((predicted[valid] - target[valid]) ** 2)

        predicted, target = an_ratio(predictions), an_ratio(targets)
        valid = ~torch.isnan(predicted) & ~torch.isnan(target)
        valid &= torch.abs(target) > 1e-6
        if torch.any(valid):
            relative = (predicted[valid] - target[valid]) / (target[valid] + 1e-6)
            percentage.append((torch.mean(torch.abs(relative)) * 100).item())

    if not percentage:
        raise RuntimeError("No evaluable predictions")
    results = {
        f"MRE_{name}": torch.cat(values).mean().item()
        for name, values in radial.items()
    }
    results["AN_MSE"] = torch.cat(squared).mean().item()
    results["AN_MAPE"] = sum(percentage) / len(percentage)
    return results
