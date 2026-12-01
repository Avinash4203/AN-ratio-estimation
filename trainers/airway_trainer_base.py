"""Training behaviour shared by the baseline and PDM-regularised trainers."""

import os

import numpy as np
import torch
from torch import autocast

from nnunetv2.training.loss.compound_losses import DC_and_CE_loss
from nnunetv2.training.loss.deep_supervision import DeepSupervisionWrapper
from nnunetv2.training.loss.dice import MemoryEfficientSoftDiceLoss
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer

from airway_augmentation import get_training_transforms

LANDMARK_CLASSES = (("PNS", 1), ("Ar", 2), ("H", 3))


class AirwayTrainerBase(nnUNetTrainer):
    """nnU-Net trainer with airway augmentation and MRE-based checkpoint selection."""

    get_training_transforms = staticmethod(get_training_transforms)

    def __init__(
        self, plans, configuration, fold, dataset_json, device=torch.device("cuda")
    ):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = 100
        self.best_val_mre = float("inf")

    def configure_rotation_dummyDA_mirroring_and_inital_patch_size(self):
        _, do_dummy_2d_data_aug, initial_patch_size, mirror_axes = (
            super().configure_rotation_dummyDA_mirroring_and_inital_patch_size()
        )
        rotation_for_DA = (-45.0 / 360.0 * 2.0 * np.pi, 45.0 / 360.0 * 2.0 * np.pi)
        return rotation_for_DA, do_dummy_2d_data_aug, initial_patch_size, mirror_axes

    def _build_base_loss(self):
        """Dice (background excluded) plus class-weighted cross-entropy."""
        return DC_and_CE_loss(
            {
                "batch_dice": self.configuration_manager.batch_dice,
                "smooth": 1e-05,
                "do_bg": False,
                "ddp": self.is_ddp,
            },
            {"weight": torch.tensor([1.0, 2.0, 2.0, 2.0], device=self.device)},
            weight_ce=1,
            weight_dice=1,
            ignore_label=self.label_manager.ignore_label,
            dice_class=MemoryEfficientSoftDiceLoss,
        )

    def _wrap_deep_supervision(self, loss):
        if not self.enable_deep_supervision:
            return loss
        scales = self._get_deep_supervision_scales()
        weights = np.array([1 / 2**i for i in range(len(scales))])
        if self.is_ddp and not self._do_i_compile():
            weights[-1] = 1e-06
        else:
            weights[-1] = 0
        weights = weights / weights.sum()
        return DeepSupervisionWrapper(loss, weights)

    @staticmethod
    def _center(mask):
        ys, xs = torch.where(mask)
        if xs.numel() == 0:
            return None
        return torch.stack([xs.float().mean(), ys.float().mean()])

    def _batch_radial_errors(self, pred_seg, gt_seg):
        """Sum radial errors per landmark over samples where both centroids exist."""
        stats = {}
        for name, _ in LANDMARK_CLASSES:
            stats[f"mre_{name}_sum"] = 0.0
            stats[f"mre_{name}_n"] = 0
        for b in range(pred_seg.shape[0]):
            for name, class_id in LANDMARK_CLASSES:
                gt = self._center(gt_seg[b] == class_id)
                pred = self._center(pred_seg[b] == class_id)
                if gt is not None and pred is not None:
                    error = torch.sqrt(torch.sum((gt - pred) ** 2))
                    stats[f"mre_{name}_sum"] += float(error.item())
                    stats[f"mre_{name}_n"] += 1
        return stats

    def validation_step(self, batch):
        out = super().validation_step(batch)
        data = batch["data"].to(self.device, non_blocking=True)
        target = batch["target"]
        if isinstance(target, list):
            target = [t.to(self.device, non_blocking=True) for t in target]
        else:
            target = target.to(self.device, non_blocking=True)
        with torch.no_grad():
            with autocast(self.device.type, enabled=self.device.type == "cuda"):
                net_output = self.network(data)
        if self.enable_deep_supervision:
            main_output = net_output[0]
            main_target = target[0]
        else:
            main_output = net_output
            main_target = target
        pred_seg = main_output.argmax(1)
        if main_target.ndim == 4 and main_target.shape[1] == 1:
            gt_seg = main_target[:, 0]
        else:
            gt_seg = main_target
        out.update(self._batch_radial_errors(pred_seg, gt_seg))
        return out

    def on_validation_epoch_end(self, val_outputs):
        """Save ``checkpoint_best_mre.pth`` when the mean landmark MRE improves."""
        super().on_validation_epoch_end(val_outputs)
        mre = {}
        for name, _ in LANDMARK_CLASSES:
            total = np.sum([o.get(f"mre_{name}_sum", 0.0) for o in val_outputs])
            count = np.sum([o.get(f"mre_{name}_n", 0) for o in val_outputs])
            mre[name] = total / count if count > 0 else float("nan")
        avg_mre = float(np.nanmean(list(mre.values())))
        self.print_to_log_file(
            f"MRE(PNS/Ar/H) - {mre['PNS']:.4f}/{mre['Ar']:.4f}/{mre['H']:.4f}"
        )
        self.print_to_log_file(f"MRE(avg) - {avg_mre:.4f}")
        all_finite = all(np.isfinite(value) for value in mre.values())
        if all_finite and np.isfinite(avg_mre) and avg_mre < self.best_val_mre:
            self.best_val_mre = avg_mre
            path = os.path.join(self.output_folder, "checkpoint_best_mre.pth")
            self.save_checkpoint(path)
            self.print_to_log_file(f"New best MRE checkpoint saved: {path}")
