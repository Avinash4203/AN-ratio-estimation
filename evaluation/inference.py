"""nnU-Net inference for one trained fold."""

from pathlib import Path

from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

PLANS = "nnUNetPlans"
CONFIGURATION = "2d"
CHECKPOINT = "checkpoint_best_mre.pth"
TRAINERS = {
    "nnU-Net": "nnUNetTrainerAirwayBaseline",
    "nnU-Net + PDM": "nnUNetTrainerAirwayPDM",
}


def model_directory(results_root, dataset, trainer):
    return Path(results_root) / dataset / f"{trainer}__{PLANS}__{CONFIGURATION}"


def predict_fold(model_dir, fold, image_paths, output_dir, device):
    """Write one segmentation PNG per input image into output_dir."""
    checkpoint = model_dir / f"fold_{fold}" / CHECKPOINT
    if not checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
    output_dir.mkdir(parents=True, exist_ok=True)
    predictor = nnUNetPredictor(
        tile_step_size=0.5,
        use_gaussian=True,
        use_mirroring=True,
        perform_everything_on_device=True,
        device=device,
        verbose=False,
        allow_tqdm=False,
        verbose_preprocessing=False,
    )
    predictor.initialize_from_trained_model_folder(
        str(model_dir), use_folds=(fold,), checkpoint_name=CHECKPOINT
    )
    suffix = "_0000.png"
    predictor.predict_from_files(
        [[str(path)] for path in image_paths],
        [str(output_dir / path.name[: -len(suffix)]) for path in image_paths],
        save_probabilities=False,
        overwrite=True,
        num_processes_preprocessing=1,
        num_processes_segmentation_export=1,
        folder_with_segs_from_prev_stage=None,
        num_parts=1,
        part_id=0,
    )
