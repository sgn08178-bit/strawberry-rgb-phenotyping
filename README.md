# Strawberry RGB phenotyping

This repository contains the numerical analysis for *A longitudinal RGB phenotyping workflow for quantifying fruit expansion and spatial coloration in strawberry*. The current study follows 38 attached strawberries in 642 RGB frames, with 2,387 fruit observations. The [earlier implementation](https://github.com/sgn08178-bit/strawberry-rgb-phenotyping/tree/6ce31230ca58b9d3af1976f4a45eacaa36bcd570) used a different cohort and model specification.

## Getting started

Use Python 3.10 in a clean environment. The pinned packages were tested with Python 3.10.19. Run the following commands from the repository root.

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

Synthetic tests cover pixel classification, calyx–apex orientation, confirmation and ordering of crossings, missing observations, fitted curves, chronological splitting and same-hour pairs. They run without any greenhouse data.

## Study analysis

The corresponding author can provide the reviewed measurement bundle upon reasonable request. Use the 38-fruit bundle described in [Input and output tables](DATA.md). Extract its files into one directory, then run

```sh
python run_analysis.py --data data --out outputs/study
```

Omit `--out` to create a timestamped directory. The program checks input hashes, derives traits from source pixel counts, refits the models and writes new numerical tables. A successful run ends with `validation.json` after checking the fitted curves, withheld predictions, crossing intervals and sample counts. Existing output directories are protected. Keep Python assertions enabled.

Manual fruit tracking, SAM2 segmentation, review of silhouettes and axes, and compilation of the image perturbations precede this analysis. The bundle contains measured counts and alternate measurements for these checks. The repository excludes raw photographs, masks, study tables and figure rendering scripts. The runner does not require a GPU.

## Measurements for a single image

```python
import cv2
from src.measurements import measure

frame = cv2.imread("frame.png")
mask = cv2.imread("mask.png", cv2.IMREAD_GRAYSCALE)
values, red_field, geometry = measure(
    frame, mask, base=(100, 40), tip=(100, 220), cm_per_pixel=1.0
)
print(values["raw_raf"], values["C_apex"])
```

Supply an 8-bit BGR frame, a matching binary mask and the reviewed calyx and apex positions in source (x, y) pixels. Replace the example coordinates. Using unit scale gives pixel area and approximate volume in cubic pixel units, even though the compatibility keys end in `cm2` and `cm3`. Physical units require a calibrated scale. Red area fraction (RAF) uses source pixels. The 160 × 160 grid represents location and can sample a source pixel more than once. The optional exclusion mask changes the color denominator while preserving the silhouette for size.

## Analytical choices

- Relative volume uses each fruit's largest observed silhouette-derived volume. The monotonic P-spline allows varying expansion rates. Whole-fruit RAF uses a Gompertz curve.
- For each response, five models compete on the same observation dates. In-series RMSE and Gaussian information criteria describe fit. The holdout withholds complete final dates and measures extrapolation. If all training RAF readings are zero, every model receives the same zero forecast. The output flags those rows.
- Fitted 10% RAF sets day zero when nearby visits are at most 36 hours apart. A long gap excludes the affected alignment or volume levels, while other supported segments remain usable.
- Regional timing uses observed RAF. Two consecutive valid readings at or above 50% within 36 hours confirm a crossing. The first reading of that uninterrupted run and the preceding reading below 50% bound the crossing. Linear interpolation estimates time. Only strictly separated intervals establish order. Lags include all pairs with both crossings confirmed.
- The primary color calculation uses the full reviewed silhouette. Separate scenarios test morning or afternoon sampling, HSV thresholds, internal occlusions, an alternate confirmation rule, frame edges and shared pixels.

See [DATA.md](DATA.md) for exact units, eligibility and output names.
