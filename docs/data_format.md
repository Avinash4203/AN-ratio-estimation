# Data format

## Study dataset

- A folder of `.jpg` radiographs (1360 x 1840 pixels in the study).
- A COCO keypoint JSON with `images`, `annotations` and `categories`. Each
  annotation holds one landmark as `keypoints = [x, y, visibility]` in original
  pixel coordinates. The U-Net comparison also needs `bbox = [x, y, width, height]`
  (50 x 50 pixels in the study).

Category names used by the study annotation file, mapped in
`configs/dataset_config.json` (`annotation_categories`):

| Landmark here | Category name in the annotation file |
|---|---|
| PNS | `PNS` |
| Ar | `A` (the file's source name for Articulare) |
| Ba | `B` |
| H | `H` |

If your file names Articulare `Ar`, change the mapping in the configuration. Other
categories are ignored.

## Prepared nnU-Net dataset

`prepare_dataset.py` writes to `$nnUNet_raw/Dataset001_Airway`:

| Item | Content |
|---|---|
| `imagesTr/case_XXXX_0000.png` | Resized to 256 x 256, then converted to grayscale |
| `labelsTr/case_XXXX.png` | Discs of radius 3: PNS 1, Ar 2, H 3 |
| `dataset.json` | nnU-Net dataset description |
| `filename_to_case.json` | Source filename to case identifier |
| `excluded_cases.json` | Cases dropped because a label map lacked PNS, Ar or H |

`splits_final.json` is written to `$nnUNet_preprocessed/Dataset001_Airway`.

`filename_to_case.json` links back to source filenames. Treat it as private data.

Landmark coordinates are scaled per axis and truncated to integers before
drawing. The agreement analysis does not use these masks.

## External dataset

The `valid` directory of CEPHA29 (Aariz), containing `Cephalograms/` and
`Annotations/Cephalometric Landmarks/Senior Orthodontists/`. Only the symbols
`Ar` (Articulare) and `PNS` are read. CEPHA29 also defines `A` (A-point), a
different landmark that is not used.
