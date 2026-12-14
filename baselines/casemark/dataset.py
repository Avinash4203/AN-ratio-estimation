"""Dataset over the cases written by baselines/adenet/prepare_data.py."""

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from strongaug import SAMPLES_PER_EPOCH, augment, heatmaps as make_heatmaps, worker_init  # noqa: E402

LANDMARK_NAMES = ["Ar", "H", "PNS"]


class CASEMarkDataset(Dataset):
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

        if image.shape != (256, 256):
            raise ValueError(f"{case_id}: unexpected image shape {image.shape}")
        if heatmaps.shape != (3, 256, 256):
            raise ValueError(f"{case_id}: unexpected heatmap shape {heatmaps.shape}")
        if coordinates.shape != (3, 2):
            raise ValueError(
                f"{case_id}: unexpected coordinate shape {coordinates.shape}"
            )

        image = torch.from_numpy(image).float().unsqueeze(0)
        heatmaps = torch.from_numpy(heatmaps).float()
        coordinates = torch.from_numpy(coordinates).float()
        if self.augment:
            image, coordinates = augment(image, coordinates)
            heatmaps = make_heatmaps(coordinates)

        return {"image": image, "heatmaps": heatmaps, "coordinates": coordinates}
