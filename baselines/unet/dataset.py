"""Landmark bounding boxes of the COCO annotations as segmentation masks."""

import json
import math
import random
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

CONFIG = Path(__file__).resolve().parents[2] / "configs" / "dataset_config.json"
KEYPOINT_NAMES = ("Ar", "H", "PNS")
NUM_KEYPOINTS = len(KEYPOINT_NAMES)
IMAGE_SIZE = (256, 256)


def fold_file_names(splits_path, mapping_path, fold):
    """Training and validation image file names of one study fold."""
    split = json.loads(Path(splits_path).read_text())[fold]
    mapping = json.loads(Path(mapping_path).read_text())
    file_of = {case: file_name for file_name, case in mapping.items()}
    return tuple({file_of[case] for case in split[key]} for key in ("train", "val"))


def flip_annotations(centers, boxes, width):
    valid = centers[:, 2] > 0
    centers[valid, 0] = width - 1 - centers[valid, 0]
    valid = boxes[:, 2] > 0
    boxes[valid, 0] = width - boxes[valid, 0] - boxes[valid, 2]
    return centers, boxes


def rotate_point(x, y, center_x, center_y, angle):
    tx, ty = x - center_x, y - center_y
    rx = tx * math.cos(angle) - ty * math.sin(angle)
    ry = tx * math.sin(angle) + ty * math.cos(angle)
    return rx + center_x, ry + center_y


def rotate_annotations(centers, boxes, width, height, angle_degrees):
    """Rotate with the image: positive angles are counter-clockwise on screen."""
    angle = math.radians(-angle_degrees)
    center_x, center_y = width / 2.0, height / 2.0

    for i in range(NUM_KEYPOINTS):
        if centers[i, 2] > 0:
            x, y = rotate_point(centers[i, 0], centers[i, 1], center_x, center_y, angle)
            centers[i, 0] = np.clip(x, 0, width - 1)
            centers[i, 1] = np.clip(y, 0, height - 1)

        if boxes[i, 2] > 0 and boxes[i, 3] > 0:
            x, y, w, h = boxes[i]
            corners = np.array(
                [[x, y], [x + w, y], [x, y + h], [x + w, y + h]], dtype=np.float32
            )
            rotated = np.array(
                [rotate_point(cx, cy, center_x, center_y, angle) for cx, cy in corners],
                dtype=np.float32,
            )
            x_min = np.clip(rotated[:, 0].min(), 0, width - 1)
            y_min = np.clip(rotated[:, 1].min(), 0, height - 1)
            x_max = np.clip(rotated[:, 0].max(), 0, width - 1)
            y_max = np.clip(rotated[:, 1].max(), 0, height - 1)
            boxes[i] = [
                x_min,
                y_min,
                max(0.0, x_max - x_min),
                max(0.0, y_max - y_min),
            ]

    return centers, boxes


def translate_annotations(centers, boxes, width, height, shift_x, shift_y):
    for i in range(NUM_KEYPOINTS):
        if centers[i, 2] > 0:
            centers[i, 0] = np.clip(centers[i, 0] + shift_x, 0, width - 1)
            centers[i, 1] = np.clip(centers[i, 1] + shift_y, 0, height - 1)

        if boxes[i, 2] > 0 and boxes[i, 3] > 0:
            x, y, w, h = boxes[i]
            x_min = np.clip(x + shift_x, 0, width - 1)
            y_min = np.clip(y + shift_y, 0, height - 1)
            x_max = np.clip(x + w + shift_x, 0, width - 1)
            y_max = np.clip(y + h + shift_y, 0, height - 1)
            boxes[i] = [
                x_min,
                y_min,
                max(0.0, x_max - x_min),
                max(0.0, y_max - y_min),
            ]

    return centers, boxes


def build_masks(boxes, width, height, target_size=IMAGE_SIZE):
    target_h, target_w = target_size
    masks = np.zeros((NUM_KEYPOINTS, target_h, target_w), dtype=np.float32)
    scale_x = target_w / width
    scale_y = target_h / height

    for index in range(NUM_KEYPOINTS):
        x, y, w, h = boxes[index]
        if w <= 0 or h <= 0:
            continue
        x1 = np.clip(int(np.floor(x * scale_x)), 0, target_w - 1)
        y1 = np.clip(int(np.floor(y * scale_y)), 0, target_h - 1)
        x2 = int(np.ceil((x + w) * scale_x))
        y2 = int(np.ceil((y + h) * scale_y))
        x2 = np.clip(max(x1 + 1, x2), 1, target_w)
        y2 = np.clip(max(y1 + 1, y2), 1, target_h)
        masks[index, y1:y2, x1:x2] = 1.0

    return masks


class LandmarkMaskDataset(Dataset):
    def __init__(self, image_dir, annotation_path, file_names, augment=False):
        self.image_dir = Path(image_dir)
        self.augment = augment

        coco = json.loads(Path(annotation_path).read_text())
        categories = json.loads(CONFIG.read_text())["annotation_categories"]
        source_names = {categories[name]: i for i, name in enumerate(KEYPOINT_NAMES)}
        self.category_index = {
            category["id"]: source_names[category["name"]]
            for category in coco["categories"]
            if category["name"] in source_names
        }
        if len(self.category_index) != NUM_KEYPOINTS:
            raise ValueError("The annotation file lacks a landmark category")

        images = {image["id"]: image for image in coco["images"]}
        self.annotations = {}
        for annotation in coco["annotations"]:
            if annotation["category_id"] in self.category_index:
                self.annotations.setdefault(annotation["image_id"], []).append(
                    annotation
                )
        self.samples = [
            (images[image_id]["file_name"], image_id)
            for image_id in self.annotations
            if images[image_id]["file_name"] in file_names
        ]
        if {name for name, _ in self.samples} != set(file_names):
            raise ValueError("Some images of the split have no annotations")

        self.transform = transforms.Compose(
            [
                transforms.Resize(
                    IMAGE_SIZE, interpolation=transforms.InterpolationMode.BILINEAR
                ),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5], std=[0.5]),
            ]
        )

    def __len__(self):
        return len(self.samples)

    def _load_annotations(self, image_id):
        centers = np.zeros((NUM_KEYPOINTS, 3), dtype=np.float32) - 1
        boxes = np.zeros((NUM_KEYPOINTS, 4), dtype=np.float32)
        for annotation in self.annotations[image_id]:
            index = self.category_index[annotation["category_id"]]
            center = None
            box = None
            if len(annotation.get("keypoints", [])) >= 3:
                center = [float(v) for v in annotation["keypoints"][:3]]
            if len(annotation.get("bbox", [])) >= 4:
                box = [float(v) for v in annotation["bbox"][:4]]
                if center is None:
                    center = [box[0] + box[2] / 2.0, box[1] + box[3] / 2.0, 1.0]
            if center is not None and center[2] > 0 and min(center[:2]) >= 0:
                centers[index] = center
            if box is not None:
                boxes[index] = box
        return centers, boxes

    def _augment(self, image, centers, boxes):
        width, height = image.size
        if random.random() < 0.5:
            image = TF.hflip(image)
            centers, boxes = flip_annotations(centers, boxes, width)

        angle = random.uniform(-12, 12)
        image = TF.rotate(
            image, angle, interpolation=transforms.InterpolationMode.BILINEAR, fill=0
        )
        centers, boxes = rotate_annotations(centers, boxes, width, height, angle)

        shift_x, shift_y = random.uniform(-20, 20), random.uniform(-20, 20)
        image = TF.affine(
            image,
            angle=0,
            translate=(int(shift_x), int(shift_y)),
            scale=1.0,
            shear=[0.0, 0.0],
            interpolation=transforms.InterpolationMode.BILINEAR,
            fill=0,
        )
        centers, boxes = translate_annotations(
            centers, boxes, width, height, shift_x, shift_y
        )

        if random.random() < 0.2:
            kernel = random.choice([5, 7, 9])
            image = transforms.GaussianBlur(kernel_size=(kernel, kernel))(image)
        return image, centers, boxes

    def __getitem__(self, index):
        file_name, image_id = self.samples[index]
        image = Image.open(self.image_dir / file_name).convert("L")
        centers, boxes = self._load_annotations(image_id)

        width, height = image.size
        if self.augment:
            image, centers, boxes = self._augment(image, centers, boxes)

        coordinates = np.ones((NUM_KEYPOINTS, 2), dtype=np.float32) * -1
        scale_x = IMAGE_SIZE[1] / width
        scale_y = IMAGE_SIZE[0] / height
        for i in range(NUM_KEYPOINTS):
            x, y, visibility = centers[i]
            if visibility > 0:
                coordinates[i] = [x * scale_x, y * scale_y]

        return {
            "image": self.transform(image),
            "masks": torch.tensor(build_masks(boxes, width, height)),
            "target_coords": torch.tensor(coordinates),
        }
