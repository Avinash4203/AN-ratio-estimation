"""The nnU-Net training augmentation of this project, applied to landmark data."""

import random
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "trainers"))
from airway_augmentation import get_training_transforms  # noqa: E402

SIZE = 256
RADIUS = 3
SAMPLES_PER_EPOCH = 250 * 28  # nnU-Net iterations per epoch times batch size

TRANSFORMS = get_training_transforms(
    patch_size=(SIZE, SIZE),
    rotation_for_DA=(-np.pi / 4, np.pi / 4),
    deep_supervision_scales=None,
    mirror_axes=(0, 1),
    do_dummy_2d_data_aug=False,
)

_grid = torch.arange(SIZE, dtype=torch.float32)


def worker_init(_):
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)
    torch.set_num_threads(1)


def discs(coordinates):
    """(1, H, W) label map with one disc per landmark, labelled 1..K."""
    seg = torch.zeros((1, SIZE, SIZE), dtype=torch.int16)
    for label, (x, y) in enumerate(coordinates.tolist(), start=1):
        inside = (_grid[None, :] - x) ** 2 + (_grid[:, None] - y) ** 2 <= RADIUS**2
        seg[0][inside] = label
    return seg


def augment(image, coordinates, transforms=TRANSFORMS):
    """image (1, H, W) float z-scored, coordinates (K, 2) as (x, y).

    A draw that pushes a landmark disc to the image border is repeated.
    """
    for _ in range(20):
        out = transforms(image=image.clone(), segmentation=discs(coordinates))
        seg = out["segmentation"][0]
        points = []
        for label in range(1, len(coordinates) + 1):
            ys, xs = torch.where(seg == label)
            if len(xs) < 4 or xs.min() == 0 or ys.min() == 0 or xs.max() == SIZE - 1 or ys.max() == SIZE - 1:
                break
            points.append(torch.stack([xs.float().mean(), ys.float().mean()]))
        else:
            return out["image"].float(), torch.stack(points)
    return image, coordinates


def heatmaps(coordinates, sigma=3.0):
    dx = _grid[None, None, :] - coordinates[:, 0, None, None]
    dy = _grid[None, :, None] - coordinates[:, 1, None, None]
    return torch.exp(-(dx**2 + dy**2) / (2.0 * sigma**2))
