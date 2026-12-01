"""Point Distribution Model shape regulariser and its combination with the segmentation loss."""

import numpy as np
import torch
import torch.nn as nn


class PDMShapeModel(nn.Module):
    """Reconstruction and boundary penalty of predicted (Ar, H, PNS) configurations."""

    POINT_ORDER = ((2, "Ar"), (3, "H"), (1, "PNS"))

    def __init__(
        self,
        mean_shape,
        components,
        eigenvalues,
        pdm_sigma,
        reconstruction_weight=1.0,
        boundary_weight=0.25,
        device=torch.device("cuda"),
    ):
        super().__init__()
        mean_shape = np.asarray(mean_shape, dtype=np.float32)
        components = np.asarray(components, dtype=np.float32)
        eigenvalues = np.asarray(eigenvalues, dtype=np.float32)
        self.register_buffer(
            "mean_shape", torch.tensor(mean_shape, dtype=torch.float32, device=device)
        )
        self.register_buffer(
            "components", torch.tensor(components, dtype=torch.float32, device=device)
        )
        self.register_buffer(
            "eigen_std",
            torch.sqrt(
                torch.clamp(
                    torch.tensor(eigenvalues, dtype=torch.float32, device=device),
                    min=1e-08,
                )
            ),
        )
        self.pdm_sigma = float(pdm_sigma)
        self.reconstruction_weight = float(reconstruction_weight)
        self.boundary_weight = float(boundary_weight)
        self.reconstruction_scale = float(max(np.sum(eigenvalues), 1e-06))
        self.eps = 1e-06

    @staticmethod
    def _differentiable_soft_coordinates(logits):
        # Softmax over classes, then each landmark channel is normalised spatially.
        logits = logits.float()
        probabilities = torch.softmax(logits, dim=1)
        batch_size, _, height, width = probabilities.shape
        y_coords = torch.arange(height, device=logits.device, dtype=logits.dtype)
        x_coords = torch.arange(width, device=logits.device, dtype=logits.dtype)
        yy, xx = torch.meshgrid(y_coords, x_coords, indexing="ij")
        coordinates = []
        for class_id, _ in PDMShapeModel.POINT_ORDER:
            probability_map = probabilities[:, class_id]
            probability_map = probability_map / (
                probability_map.flatten(1).sum(dim=1).view(batch_size, 1, 1) + 1e-08
            )
            x = torch.sum(xx.view(1, height, width) * probability_map, dim=(1, 2))
            y = torch.sum(yy.view(1, height, width) * probability_map, dim=(1, 2))
            coordinates.append(torch.stack([x, y], dim=-1))
        return torch.stack(coordinates, dim=1)

    def _align_to_mean(self, points):
        """Centre, scale to unit Frobenius norm and Procrustes-align to the GPA mean."""
        centered = points - points.mean(dim=1, keepdim=True)
        scale = torch.sqrt(torch.sum(centered**2, dim=(1, 2), keepdim=True) + self.eps)
        normalized = centered / scale
        mean_points = self.mean_shape.view(1, 3, 2).to(
            device=points.device, dtype=points.dtype
        )
        cross_covariance = normalized.transpose(1, 2) @ mean_points
        with torch.autocast(device_type=points.device.type, enabled=False):
            u, _, vh = torch.linalg.svd(cross_covariance.float(), full_matrices=False)
            rotation = u @ vh
            aligned = normalized.float() @ rotation
        return aligned

    def forward(self, logits):
        points = self._differentiable_soft_coordinates(logits)
        aligned = self._align_to_mean(points)
        batch_size = aligned.shape[0]
        aligned_flat = aligned.reshape(batch_size, -1)
        mean_flat = self.mean_shape.to(device=logits.device, dtype=logits.dtype).view(
            1, -1
        )
        components = self.components.to(device=logits.device, dtype=logits.dtype)
        eigen_std = self.eigen_std.to(device=logits.device, dtype=logits.dtype)
        # b = P^T (x - mean), x_hat = mean + P b
        coefficients = (aligned_flat - mean_flat) @ components
        reconstruction = mean_flat + coefficients @ components.T
        reconstruction_error = (aligned_flat - reconstruction) ** 2
        reconstruction_error = (
            reconstruction_error.mean(dim=1) / self.reconstruction_scale
        )
        # Penalise |b_k / sqrt(lambda_k)| beyond pdm_sigma.
        standardized_coefficients = coefficients / eigen_std.clamp_min(self.eps)
        boundary_violation = (
            torch.relu(torch.abs(standardized_coefficients) - self.pdm_sigma) ** 2
        )
        boundary_loss = boundary_violation.mean(dim=1)
        loss = (
            self.reconstruction_weight * reconstruction_error
            + self.boundary_weight * boundary_loss
        )
        return loss.mean()


class PDMCombinedLoss(nn.Module):
    """Segmentation loss, plus the shape penalty on the full-resolution output only."""

    def __init__(self, base_loss, pdm_loss, lambda_pdm, full_resolution):
        super().__init__()
        self.base_loss = base_loss
        self.pdm_loss = pdm_loss
        self.lambda_pdm = float(lambda_pdm)
        self.full_resolution = tuple(full_resolution)

    def forward(self, output, target):
        base = self.base_loss(output, target)
        if tuple(output.shape[2:]) != self.full_resolution:
            return base
        pdm = self.pdm_loss(output)
        return base + self.lambda_pdm * pdm
