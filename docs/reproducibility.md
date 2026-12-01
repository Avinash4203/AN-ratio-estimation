# Reproducibility

## Cross-validation and seeds

- `KFold(n_splits=5, shuffle=True, random_state=42)` over the sorted case
  identifiers. The split depends on the image filenames sorting identically.
- Bootstrap seed 42.
- Network initialisation, sampling and augmentation are **not seeded**.
  Retraining gives different weights and somewhat different numbers.

## Verification against the reported results

Run with the study checkpoints (not distributed) and this code:

| Result | Outcome |
|---|---|
| Table 1 | All reported values and intervals reproduced to four decimals |
| Table 2, aggregation of the archived per-case files | Reproduced exactly at reported precision |
| Table 2, fresh inference | Baseline AN-MSE 2.960 (reported 2.961); PDM MRE H 2.716 +/- 0.158 (reported 2.715 +/- 0.159); all other values equal |
| Table 3, scoring the original predicted masks | Reproduced exactly |
| Table 3, fresh inference | Within 0.001 pixels |

The small differences under fresh inference arise with identical inputs and
reference labels; they are attributed to GPU numerical non-determinism.

## Software

Python 3.11, PyTorch 2.14.0, nnU-Net 2.8.1, driver 595.99.02, CUDA toolkit 12.8.
Other pins are in `requirements.txt`.
