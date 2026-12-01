# Methodology as implemented

This page describes what the code does.

## Network and optimisation

| Setting | Value |
|---|---|
| Network | nnU-Net `PlainConvUNet`, 2D, 7 stages, features 32, 64, 128, 256, 512, 512, 512 |
| Patch / batch size | 256 x 256 / 28 |
| Normalisation of inputs | nnU-Net z-score per image |
| Optimiser | SGD, learning rate 0.01, momentum 0.99, Nesterov, weight decay 3e-5 |
| Schedule | Polynomial decay, 100 epochs of 250 iterations |
| Validation during training | 50 iterations per epoch |
| Foreground oversampling | 0.33 |
| Deep supervision weights | 0.5161, 0.2581, 0.1290, 0.0645, 0.0323, 0 |

## Augmentation

Spatial: rotation up to 45 degrees (probability 0.35), scaling 0.6 to 1.5
(0.35), elastic deformation (0.3). Intensity: Gaussian noise, Gaussian blur,
brightness, contrast, low-resolution simulation and gamma. Mirroring along both
axes. Probabilities are in `trainers/airway_augmentation.py`.

## Segmentation loss

Soft Dice (background excluded, batch Dice) plus cross-entropy with weights
[1, 2, 2, 2].

## Shape model

Fitted per fold on the training-case label-map centroids, ordered (Ar, H, PNS):

1. Centre each configuration and scale it to unit Frobenius norm.
2. Generalized Procrustes Analysis: rotate to the reference, set the reference to
   the re-normalised mean, repeat until the change is below 1e-7 (at most 50
   iterations). The orthogonal alignment does not forbid reflections.
3. PCA of the aligned six-dimensional vectors; keep the modes explaining at least
   95% of variance (two modes in each study fold).

The saved `mean_shape` is the unit-norm GPA reference.

## PDM loss

1. Softmax over the four classes. Each landmark channel is then divided by its
   spatial sum and the expected (x, y) position is taken.
2. The predicted configuration is centred, normalised and aligned to
   `mean_shape`.
3. With `mu = mean_shape`: `b = P^T (x - mu)` and `x_hat = mu + P b`. The same
   mean is used for alignment, projection and reconstruction. PCA modes were
   estimated about the arithmetic mean of the aligned training shapes, which
   differs from `mu` because `mu` is re-normalised to unit norm.
4. `L_rec = mean((x - x_hat)^2) / sum(lambda_k)`
5. `L_bd = mean_k(max(0, |b_k / sqrt(lambda_k)| - 3)^2)`
6. `L_PDM = L_rec + 0.25 L_bd`, averaged over the batch.

`0.02 * L_PDM` is added to the segmentation loss of the full-resolution output,
inside the deep-supervision wrapper. It is therefore multiplied by that output's
deep-supervision weight (0.5161) in the total loss.

## Checkpoint selection

After each epoch, the radial error between predicted and reference region
centroids is averaged per landmark over the validation patches in which both
exist. The checkpoint with the lowest mean of the three is saved. These patches
come from the same fold that is later reported; there is no separate test split.

## Inference and metrics

nnU-Net inference with test-time mirroring and Gaussian weighting. Landmarks are
centroids of the argmax segmentation, in 256 x 256 coordinates.

| Metric | Definition |
|---|---|
| MRE | Mean Euclidean distance per landmark, pixels |
| AN-MSE | Mean `(R_gt - R_pred)^2` |
| AN-MAPE | Mean `100 * |R_gt - R_pred| / R_gt` |

`R` is R3 computed from centroids. `R_gt` uses the centroids of the reference
label maps.

## Agreement analysis

R3 and R4 from the original annotation coordinates. Pearson, Spearman, R squared,
Lin's CCC, ICC(A,1), MAE, RMSE and Bland-Altman bias with limits at
bias +/- 1.96 SD of `R3 - R4`. Percentile 95% intervals from 10,000 paired
bootstrap resamples (seed 42).
