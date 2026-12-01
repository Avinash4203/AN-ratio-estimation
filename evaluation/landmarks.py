"""Landmark coordinates, radial error and the three-landmark AN ratio."""

from pathlib import Path

import numpy as np
from PIL import Image

LANDMARKS = {"PNS": 1, "Ar": 2, "H": 3}


def load_segmentation(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Segmentation not found: {path}")
    array = np.asarray(Image.open(path))
    if array.ndim == 3:
        array = array[..., 0]
    if array.ndim != 2:
        raise ValueError(f"Expected a 2D segmentation: {path}")
    return array


def centroid(segmentation, class_id):
    """Centroid (x, y) of all pixels assigned to a class, or None if absent."""
    ys, xs = np.where(segmentation == class_id)
    if len(xs) == 0:
        return None
    return float(xs.mean()), float(ys.mean())


def distance(p1, p2):
    return float(np.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2))
