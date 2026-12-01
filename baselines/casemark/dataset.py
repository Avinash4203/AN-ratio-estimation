"""Dataset over the cases written by baselines/adenet/prepare_data.py."""

import numpy as np
import torch
from torch.utils.data import Dataset

LANDMARK_NAMES = ["Ar", "H", "PNS"]


class CASEMarkDataset(Dataset):
    def __init__(self, case_dir, case_ids):
        self.case_dir = case_dir
        self.case_ids = list(case_ids)

    def __len__(self):
        return len(self.case_ids)

    def __getitem__(self, index):
        case_id = self.case_ids[index]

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

        return {
            "image": torch.from_numpy(image).float().unsqueeze(0),
            "heatmaps": torch.from_numpy(heatmaps).float(),
            "coordinates": torch.from_numpy(coordinates).float(),
        }
