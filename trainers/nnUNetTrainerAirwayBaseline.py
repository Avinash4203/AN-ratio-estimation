"""Baseline nnU-Net trainer (Dice and weighted cross-entropy)."""

from airway_trainer_base import AirwayTrainerBase


class nnUNetTrainerAirwayBaseline(AirwayTrainerBase):

    def _build_loss(self):
        return self._wrap_deep_supervision(self._build_base_loss())
