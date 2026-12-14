"""Pose trainer whose training samples go through the nnU-Net augmentation."""

import sys
from pathlib import Path

import numpy as np
import torch
from ultralytics.data.dataset import YOLODataset
from ultralytics.models.yolo.pose import PoseTrainer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from strongaug import SAMPLES_PER_EPOCH, SIZE, augment  # noqa: E402

CASES = None  # set by train.py to the folder of .npz cases


class StrongDataset(YOLODataset):
    def __len__(self):
        return SAMPLES_PER_EPOCH

    def __getitem__(self, index):
        index = index % len(self.im_files)
        sample = super().__getitem__(index)
        case = Path(self.im_files[index]).stem
        with np.load(Path(CASES) / f"{case}.npz") as data:
            image = torch.from_numpy(data["image"].copy()).float()[None]
            points = torch.from_numpy(data["coordinates"].copy()).float()
        image, points = augment(image, points)
        gray = torch.round((image.clamp(-3, 3) + 3) / 6 * 255).to(torch.uint8)
        if sample["keypoints"].shape != (1, 3, 3) or sample["img"].shape != (3, SIZE, SIZE):
            raise RuntimeError(f"{case}: unexpected sample layout")
        keypoints = sample["keypoints"].clone()
        keypoints[0, :, :2] = points / SIZE
        keypoints[0, :, 2] = 2
        sample["img"] = gray.repeat(3, 1, 1)
        sample["keypoints"] = keypoints
        sample["bboxes"] = torch.tensor([[0.5, 0.5, 1.0, 1.0]], dtype=sample["bboxes"].dtype)
        return sample


class StrongPoseTrainer(PoseTrainer):
    def build_dataset(self, img_path, mode="train", batch=None):
        dataset = super().build_dataset(img_path, mode, batch)
        if mode == "train":
            dataset.__class__ = StrongDataset
        return dataset
