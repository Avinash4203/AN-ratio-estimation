"""Fold-specific shape-model construction: Generalized Procrustes Analysis followed by PCA."""

import csv
from pathlib import Path

import cv2
import numpy as np

from airway_pdm_loss import PDMShapeModel


def _load_landmark_points_from_png(path):
    segmentation = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if segmentation is None:
        raise RuntimeError(f"Could not read label: {path}")
    if segmentation.ndim != 2:
        raise RuntimeError(f"Expected 2D label map: {path}")
    points = []
    for class_id, _ in PDMShapeModel.POINT_ORDER:
        ys, xs = np.where(segmentation == class_id)
        if xs.size == 0:
            return None
        points.append([float(xs.mean()), float(ys.mean())])
    return np.asarray(points, dtype=np.float64)


def _load_training_points(label_dir, case_id):
    path = label_dir / f"{case_id}.png"
    if not path.exists():
        raise FileNotFoundError(f"Training label not found for {case_id}")
    return _load_landmark_points_from_png(path)


def _normalize_shape(points):
    centered = points - points.mean(axis=0, keepdims=True)
    scale = np.sqrt(np.sum(centered**2))
    if scale <= 1e-12:
        raise RuntimeError("Degenerate landmark configuration.")
    return centered / scale


def _align_numpy(points, reference):
    x = _normalize_shape(points)
    r = _normalize_shape(reference)
    h = x.T @ r
    u, _, vt = np.linalg.svd(h)
    rotation = u @ vt
    return x @ rotation


def _fit_generalized_procrustes(shapes, max_iterations=50, tolerance=1e-07):
    normalized = [_normalize_shape(shape) for shape in shapes]
    mean_shape = np.mean(normalized, axis=0)
    mean_shape = _normalize_shape(mean_shape)
    for _ in range(max_iterations):
        aligned = [_align_numpy(shape, mean_shape) for shape in shapes]
        new_mean = np.mean(aligned, axis=0)
        new_mean = _normalize_shape(new_mean)
        change = np.linalg.norm(new_mean - mean_shape)
        mean_shape = new_mean
        if change < tolerance:
            break
    aligned = np.stack([_align_numpy(shape, mean_shape) for shape in shapes], axis=0)
    return (mean_shape, aligned)


def fit_pdm_from_training_cases(label_dir, train_cases, variance_target=0.95):
    """Fit GPA and PCA to the landmark centroids of the given training cases."""
    shapes = []
    for case_id in sorted(train_cases):
        points = _load_training_points(label_dir, case_id)
        if points is None:
            continue
        shapes.append(points)
    if len(shapes) < 3:
        raise RuntimeError(
            "At least three complete training shapes are required to fit the PDM."
        )
    mean_shape, aligned = _fit_generalized_procrustes(shapes)
    data = aligned.reshape(aligned.shape[0], -1)
    centered = data - data.mean(axis=0, keepdims=True)
    covariance = centered.T @ centered / max(centered.shape[0] - 1, 1)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]
    eigenvalues = np.maximum(eigenvalues, 0.0)
    total_variance = float(eigenvalues.sum())
    if total_variance <= 1e-12:
        raise RuntimeError(
            "Training landmark shapes have essentially zero statistical variation after alignment."
        )
    positive = eigenvalues > total_variance * 1e-08
    eigenvalues = eigenvalues[positive]
    eigenvectors = eigenvectors[:, positive]
    cumulative = np.cumsum(eigenvalues) / eigenvalues.sum()
    num_modes = int(np.searchsorted(cumulative, variance_target) + 1)
    num_modes = min(max(1, num_modes), eigenvalues.size)
    retained_eigenvalues = eigenvalues[:num_modes]
    components = eigenvectors[:, :num_modes]
    explained_variance = float(retained_eigenvalues.sum() / eigenvalues.sum())
    return {
        "mean_shape": mean_shape,
        "components": components,
        "eigenvalues": retained_eigenvalues,
        "explained_variance": explained_variance,
        "num_modes": num_modes,
    }


def _save_pdm_model(output_folder, model_data):
    output_folder = Path(output_folder)
    output_folder.mkdir(parents=True, exist_ok=True)
    output_file = output_folder / "pdm_model.npz"
    np.savez(
        output_file,
        mean_shape=model_data["mean_shape"],
        components=model_data["components"],
        eigenvalues=model_data["eigenvalues"],
        explained_variance=model_data["explained_variance"],
        num_modes=model_data["num_modes"],
    )
    summary_file = output_folder / "pdm_summary.csv"
    with open(summary_file, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["num_modes", "explained_variance"])
        writer.writerow([model_data["num_modes"], model_data["explained_variance"]])
        writer.writerow([])
        writer.writerow(["mode", "eigenvalue", "standard_deviation"])
        for index, value in enumerate(model_data["eigenvalues"], start=1):
            writer.writerow([index, float(value), float(np.sqrt(value))])
    return (output_file, summary_file)
