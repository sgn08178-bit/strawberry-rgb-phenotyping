# Measurement bundle and numerical output

## Input contract

Place the six files below and `sha256.json` directly in the input directory. The manifest maps each filename to its SHA-256 digest. All observation joins use unique `id` values. CSV files use UTF-8, a header and NA for missing values. The program reads numeric values with round-trip precision.

| File | Required contents |
| --- | --- |
| observations.csv | One row per fruit and nominal imaging time. See fields below. |
| fields.npz | Unicode `ids` and an equally ordered `binary` array of shape (observations, 160, 160). Red is 1, nonred is 0, and pixels without valid support are NaN. |
| thresholds.csv | One row per ID with `strict_G_` and `loose_G_` regional RAF columns, in fractions. Strict HSV uses H ≤ 10 or H ≥ 170, S ≥ 75, V ≥ 45. Loose uses H ≤ 14 or H ≥ 166, S ≥ 55, V ≥ 25. |
| exclusions.csv | Reviewed IDs with alternative `raw_raf`, `C_apex`, `C_middle`, `C_calyx`, `excluded_pixels` and boundary changes `erode_whole_pp`, `dilate_whole_pp`. Only these observations change in the exclusion scenario. |
| unshared.csv | IDs with shared pixels removed from both masks. Alternate fractions are `apex_reduced`, `middle_reduced` and `calyx_reduced`. |
| perturbations.csv | Partially colored observations with maximum absolute regional changes `rotation_pp`, `erosion_pp` and the three regional fractions for each prefix `reference_G_`, `strict_G_` and `loose_G_`. |

### Observation fields

- `fruit`, `id`, `frame_id`, `timestamp` identify a fruit, an observation, its frame, and the nominal local date and time. Block is the fruit identifier prefix before the hyphen. `side` and `axis_source` describe the selected view and orientation review.
- `area_px2`, `visible_pixels`, `red_pixels`, `n_{region}`, `nred_{region}` are pixel counts. Regions are apex, middle and calyx. Regional RAF needs at least 30 pixels. The whole silhouette is the primary color domain.
- `approx_volume_px3` uses the reviewed axis. `volume_input` is the same volume in the solver's original per-fruit units. The loader checks that both series have identical ratios to the observed maximum. `preliminary_volume` is in cubic pixel units and only sets full-series sigmoid bounds through the median over the last three calendar days. Training-only bounds use reviewed training measurements.
- `touches_image_edge` and `occlusion_reviewed` are boolean indicators.

## Output guide

| Manuscript content | Outputs |
| --- | --- |
| Sampling and coverage | blocks.csv, coverage.csv |
| Fitted series and model comparison, Table S2 | fits.csv, coefficients.csv, models.csv, models_by_fruit.csv, holdout.csv |
| Alignment and common relative volumes | alignment_times.csv, alignment_values.csv, alignment_summary.csv |
| Regional crossings, Table 3 and Table S1 | regional_crossings.csv, regional_lags.csv, regional_order.csv, regional_summary.csv |
| Regional RAF and maps, Table S3 | regional_bins.csv, regional_bins_visits.csv, regional_fields.npz, daily.csv, daily_per_fruit.csv, daily_values.npz, near_half.csv |
| Sensitivity, Table 4 | sensitivity_*.csv, occlusion.csv, perturbation_summary.csv |
| 24-hour comparisons, Tables S4 and S5 | intervals.csv, growth_*.csv, area_pairs.csv, volume_pairs.csv, stage_coverage.csv, within_stage.csv |

Day zero is the fitted whole-fruit RAF crossing at 10%. Only rows with `anchor_included` contribute to aligned summaries. Regional crossing times use hours since each fruit's first visit. C means confirmed, U reached without confirmation, NR never reached, L already above threshold at entry and I fewer than six readings. A–M, M–C and A–C use second minus first. Positive lags place the first region earlier in the interpolation. Use `resolved` to assess order from the observation intervals.

Model errors use percentage points. The final dates after the first floor(0.8 × number of dates) form the holdout. A spline continues along its terminal slope. The full-record maximum supplies the reporting scale. `zero_raf_rule` marks the shared zero forecast for all-zero training series. The holdout depends on a different eligibility rule from the information criteria.

Within-fruit differences from the lowest AIC or AICc require all five criteria to be finite for that fruit and criterion. An AICc needs n > p + 1 with p including the residual variance. A difference below 0.000001 counts as a tied minimum. The Best counts can therefore sum to more than the number of eligible fruits. Errors and criterion differences are medians across the eligible fruits.
