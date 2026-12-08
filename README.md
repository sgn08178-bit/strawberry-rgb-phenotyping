# Strawberry RGB phenotyping

Python code for measuring fruit expansion and visible red coloration in repeated RGB images of attached strawberries. The workflow compares whole-fruit red area fraction (RAF) with regional RAF along the reviewed calyx-to-apex axis.

## Try the measurements without study data

Use Python 3.10 in a clean environment. From the repository root, run

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

The tests use a synthetic color pattern to check axis orientation, regional RAF, and the effect of excluding pixels from color measurements while retaining the fruit silhouette for size measurements.

For an individual observation, supply an 8-bit OpenCV BGR image, a binary fruit mask, the two axis endpoints in source-image pixel coordinates, and the image scale.

```python
import cv2
from src.measurements import measure

frame = cv2.imread("frame.png")
mask = cv2.imread("mask.png", cv2.IMREAD_GRAYSCALE)
# Replace the example coordinates and scale with the reviewed values for this frame.
values, red_field, geometry = measure(
    frame, mask, base=(100, 40), tip=(100, 220), cm_per_pixel=0.01
)
print(values["raw_raf"], values["C_apex"])
```

The base points toward the calyx and the tip toward the apex. An optional same-size 2D exclusion mask marks pixels to omit from color measurements with nonzero values. RAF is a fraction from 0 to 1 computed on valid source pixels. The 160 × 160 field records red and nonred positions with NaN outside valid color support. Projected area is in cm². Approximate volume in cm³ assumes circular cross-sections along the silhouette axis.

## Reproduce the study analyses

The study runner starts with reviewed observation tables and spatial fields. It expects the study cohort and checks the inputs against reference tables. Fruit identification, SAM2 segmentation and manual review precede this step. The standalone measurement function above can be used independently.

1. Request the analysis input bundle from the corresponding author. Extract it under `data/` in the repository root. The bundle includes `sha256.json`, `observations.csv`, `hsv.csv`, `fields.npz`, saved fit parameters, and reference tables.
2. Install the main requirements as above.
3. Run `python run_analysis.py`. Each execution writes tables, numerical arrays, a log and `validation.json` under a new folder in `outputs/`. Run with assertions enabled.

To check the RAF fits as well, create a separate Python 3.13 environment and install `requirements-fit.txt` there. Use the main Python 3.10 environment to launch

```sh
python run_analysis.py --fit-python /path/to/python3.13
```

The fit check reuses the saved approximate-volume parameters. The output filenames retain manuscript identifiers for cross-referencing the numerical tables. No plotting libraries are required.

## Analysis guide

- `src/transitions.py` estimates regional 50% RAF crossings, compares crossing intervals, and checks sensitivity to the confirmation rule and HSV thresholds.
- `src/growth_24h.py` and `src/conditional_growth.py` implement the supplementary same-hour growth comparisons.
- `src/representative.py` and `src/trajectories.py` check fitted trajectories.
- `src/spatial_summary.py` summarizes normalized coloration fields.
- `src/alignment.py` aligns trajectories at fitted 10% RAF and summarizes volume and coloration over supported intervals.
- `src/verify.py` checks generated results against the supplied references.

## Data availability

The study data are available from the corresponding author upon reasonable request. This repository contains code, setup instructions and synthetic tests. Study images, annotations, measurements, model parameters and generated results are distributed separately from the code.
