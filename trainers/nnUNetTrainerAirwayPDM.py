"""nnU-Net trainer with Point Distribution Model shape regularisation."""

import json
import os
from pathlib import Path

import torch

from airway_pdm_fitting import _save_pdm_model, fit_pdm_from_training_cases
from airway_pdm_loss import PDMCombinedLoss, PDMShapeModel
from airway_trainer_base import AirwayTrainerBase


class nnUNetTrainerAirwayPDM(AirwayTrainerBase):

    def __init__(
        self, plans, configuration, fold, dataset_json, device=torch.device("cuda")
    ):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.pdm_variance_target = 0.95
        self.pdm_sigma = 3.0
        self.pdm_lambda = 0.02
        self.pdm_reconstruction_weight = 1.0
        self.pdm_boundary_weight = 0.25

    def _build_pdm(self):
        """Fit the shape model on the training cases of the current fold only."""
        dataset = self.plans_manager.dataset_name
        split_path = (
            Path(os.environ["nnUNet_preprocessed"]) / dataset / "splits_final.json"
        )
        if not split_path.exists():
            raise FileNotFoundError(f"PDM split file not found: {split_path}")
        with open(split_path) as f:
            train_cases = sorted(json.load(f)[self.fold]["train"])
        label_dir = Path(os.environ["nnUNet_raw"]) / dataset / "labelsTr"
        if not label_dir.exists():
            raise FileNotFoundError(f"PDM label directory not found: {label_dir}")

        model_data = fit_pdm_from_training_cases(
            label_dir=label_dir,
            train_cases=train_cases,
            variance_target=self.pdm_variance_target,
        )
        shape_model = PDMShapeModel(
            mean_shape=model_data["mean_shape"],
            components=model_data["components"],
            eigenvalues=model_data["eigenvalues"],
            pdm_sigma=self.pdm_sigma,
            reconstruction_weight=self.pdm_reconstruction_weight,
            boundary_weight=self.pdm_boundary_weight,
            device=self.device,
        )
        model_file, _ = _save_pdm_model(self.output_folder, model_data)
        self.print_to_log_file(f"PDM modes - {model_data['num_modes']}")
        self.print_to_log_file(
            f"PDM explained variance - {model_data['explained_variance']:.6f}"
        )
        self.print_to_log_file(f"PDM lambda - {self.pdm_lambda:.6f}")
        self.print_to_log_file(f"PDM model - {model_file}")
        return shape_model

    def _build_loss(self):
        loss = PDMCombinedLoss(
            base_loss=self._build_base_loss(),
            pdm_loss=self._build_pdm(),
            lambda_pdm=self.pdm_lambda,
            full_resolution=self.configuration_manager.patch_size,
        )
        return self._wrap_deep_supervision(loss)
