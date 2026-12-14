  # Improving Estimation of Adenoidal–Nasopharyngeal Ratio from Lateral Cephalograms using Anatomical Constraints

Code accompanying the MIDL 2027 submission of the same title (under review).

## Overview

The adenoidal-nasopharyngeal (AN) ratio is measured from anatomical landmarks on
lateral cephalograms, so localisation errors propagate into the measurement. This
repository implements a three-landmark ratio, automated localisation of the three
landmarks with nnU-Net v2, and a Point Distribution Model (PDM) shape
regulariser applied during training.

| Landmark | Meaning | Label value |
|---|---|---|
| PNS | Posterior Nasal Spine | 1 |
| Ar | Articulare | 2 |
| H | Adenoid maximum point | 3 |

Background is 0. A fourth landmark, Basion (Ba), is used only for the
four-landmark reference ratio.

    R3 = ||Ar - H|| / ||Ar - PNS||
    R4 = ||H - C|| / ||PNS - C||,   C = projection of H onto the line through Ar and Ba

## Method

- **Baseline:** 2D nnU-Net (seven stages) trained with Dice loss (background
  excluded) and cross-entropy with class weights 1, 2, 2, 2, with deep supervision.
- **PDM:** the same network and settings, adding `0.02 * L_PDM` to the loss of the
  full-resolution output. `L_PDM` is a reconstruction error plus 0.25 times a
  boundary penalty beyond three standard deviations, computed from soft-argmax
  coordinates against a shape model fitted on the training cases of each fold.
- **Inference:** each landmark is the centroid of its predicted (argmax)
  segmentation region. The PDM is not used at inference.

[docs/methodology.md](docs/methodology.md) gives the exact definitions as
implemented.

## Repository structure

| Path | Content |
|---|---|
| `trainers/` | nnU-Net trainers, augmentation, shape-model fitting and loss |
| `data_preparation/` | Study and external dataset preparation |
| `baselines/` | U-Net, AdeNet, CASEMark and YOLOv8-Pose comparison models |
| `evaluation/` | Inference and the analyses behind Tables 1-3 |
| `scripts/` | Environment setup, preprocessing, training and evaluation |
| `configs/` | Dataset settings and the nnU-Net plans |
| `docs/` | Methodology, data format, reproducibility notes |

## Environment

Python 3.11 and a CUDA-capable GPU. The reported results used PyTorch 2.14.0.

```bash
conda create -n airway python=3.11
conda activate airway
pip install -r requirements.txt
```

If your CUDA version needs a different PyTorch build, install it first following
the PyTorch instructions; results with other versions have not been checked.

## Data

Neither the study radiographs nor their annotations are included.
[docs/data_format.md](docs/data_format.md) describes the expected inputs. The
external set is the validation split of the public CEPHA29 (Aariz) dataset.

All commands below run from the repository root. Set up the nnU-Net directories
once per shell:

```bash
source scripts/setup_env.sh /path/to/workspace
python data_preparation/prepare_dataset.py \
    --images /path/to/study/images --annotations /path/to/annotations.json
bash scripts/preprocess.sh
```

Use an nnU-Net installation without other trainers of the same names: nnU-Net
searches its own package before `trainers/`.

## Training

```bash
bash scripts/run_baseline_cv.sh
bash scripts/run_pdm_cv.sh
```

Each fold trains for 100 epochs and saves `checkpoint_best_mre.pth`.

## U-Net comparison

A U-Net with six encoder stages (64 to 2048 channels) trained on the annotation
bounding boxes as per-landmark masks with binary cross-entropy and Dice loss,
using AdamW (learning rate 1e-4, weight decay 0.01), cosine scheduling, batch
size 16 and 120 epochs. The checkpoint with the lowest AN-MAPE on the validation
fold is kept. Landmarks are the centroid of the largest region above 0.5, or the
most probable pixel if there is none. `--augmentation` enables flips, rotations,
translations and blur; `--no-augmentation` disables them.

The script reads the original images and uses the same folds as the nnU-Net
models, written by the dataset preparation above:

```bash
pip install -r baselines/unet/requirements.txt
python baselines/unet/train.py --augmentation \
    --images /path/to/study/images --annotations /path/to/annotations.json \
    --output_dir outputs/unet/models
python baselines/unet/evaluate.py \
    --images /path/to/study/images --annotations /path/to/annotations.json \
    --model_dir outputs/unet/models --output_dir outputs/unet/evaluation
```



## Augmentation and decoding of the comparison models

AdeNet, CASEMark and YOLOv8-Pose are trained with the same augmentation as the
nnU-Net models (`baselines/strongaug.py`, which uses
`trainers/airway_augmentation.py`), with 7000 samples per epoch for 100 epochs.
Each is evaluated with mirroring at test time.

## AdeNet comparison

An implementation of AdeNet (Rao et al., 2024) adapted to the three landmarks.
It uses the same fold assignments, AdamW (learning rate 1e-4, weight decay
1e-4), batch size 2, reduce-on-plateau scheduling and soft-argmax coordinates.
After the dataset preparation above:

```bash
python baselines/adenet/prepare_data.py --output_dir outputs/adenet/data
python baselines/adenet/train.py --all-folds \
    --data_dir outputs/adenet/data --output_dir outputs/adenet/models
python baselines/adenet/evaluate.py --data_dir outputs/adenet/data \
    --model_dir outputs/adenet/models --output_dir outputs/adenet/evaluation
```

## CASEMark comparison

An implementation of CASEMark (Huang et al., 2025) adapted to the three
landmarks. It uses the data written by the AdeNet preparation step. The loss is
mean squared error on Gaussian heatmaps (auxiliary output weighted by 3), with
AdamW (learning rate 5e-5, weight decay 0.01), batch size 16 and
reduce-on-plateau scheduling. Landmarks are decoded as the heatmap maximum, and
the checkpoint with the lowest validation radial error is evaluated.

```bash
python baselines/casemark/train.py --all-folds \
    --data_dir outputs/adenet/data --output_dir outputs/casemark/models
python baselines/casemark/evaluate.py --data_dir outputs/adenet/data \
    --model_dir outputs/casemark/models --output_dir outputs/casemark/evaluation
```

## YOLOv8-Pose comparison

Ultralytics YOLOv8n-pose, initialised from COCO-pretrained weights, with a
full-image bounding box and the three landmarks as keypoints. Training uses AdamW
(learning rate 0.001, cosine schedule) and batch size 16. The checkpoint with the
lowest validation radial error (`best_mre.pt`) is evaluated, because with a
full-image box the Ultralytics mAP cannot rank checkpoints by landmark accuracy.
It uses the data written by the AdeNet preparation step. Ultralytics is
distributed under its own licence.

```bash
pip install -r baselines/yolov8/requirements.txt
python baselines/yolov8/prepare_data.py \
    --data_dir outputs/adenet/data --output_dir outputs/yolov8/datasets
python baselines/yolov8/train.py --data_dir outputs/adenet/data \
    --dataset_dir outputs/yolov8/datasets --output_dir outputs/yolov8/runs
python baselines/yolov8/evaluate.py --data_dir outputs/adenet/data \
    --dataset_dir outputs/yolov8/datasets --model_dir outputs/yolov8/runs \
    --output_dir outputs/yolov8/evaluation
```

## Evaluation

Run all three analyses (trained models are read from `$nnUNet_results`):

```bash
bash scripts/run_evaluation.sh /path/to/annotations.json /path/to/Aariz/valid outputs
```

Or individually:

| Result | Command |
|---|---|
| Table 1, Figure 3 | `python evaluation/agreement_analysis.py --annotations ANN.json --case_mapping "$nnUNet_raw/Dataset001_Airway/filename_to_case.json" --output_dir outputs/agreement` |
| Table 2 (nnU-Net rows) | `python evaluation/evaluate_cross_validation.py --output_dir outputs/cross_validation` |
| Table 3 | `python data_preparation/prepare_external_dataset.py --split_dir /path/to/Aariz/valid --output_dir outputs/external_data` then `python evaluation/evaluate_external.py --data_dir outputs/external_data --output_dir outputs/external` |


## Citation

The manuscript is under review; publication details are not yet available.

```bibtex
@unpublished{anratio_midl2027,
  title  = {Improving Estimation of Adenoidal–Nasopharyngeal Ratio from Lateral Cephalograms using Anatomical Constraints},
  author = {Anonymized Authors},
  note   = {Under review at MIDL 2027},
  year   = {2027}
}
```

## Acknowledgements

Built on [nnU-Net v2](https://github.com/MIC-DKFZ/nnUNet). The augmentation
pipeline in `trainers/airway_augmentation.py` is adapted from it (Apache-2.0).
