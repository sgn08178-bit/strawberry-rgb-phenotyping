"""Load the restricted measurement bundle and derive traits from pixel counts."""

import hashlib
import json

import numpy as np
import pandas as pd

ZONES = ["apex", "middle", "calyx"]
FILES = {
    "observations.csv",
    "exclusions.csv",
    "thresholds.csv",
    "unshared.csv",
    "perturbations.csv",
    "fields.npz",
}


def read(path, **kwargs):
    return pd.read_csv(path, float_precision="round_trip", **kwargs)


def save(d, path):
    d.to_csv(path, na_rep="NA", index=False)


def load(root):
    manifest = json.loads((root / "sha256.json").read_text(encoding="utf-8"))
    if set(manifest) != FILES:
        raise ValueError("Unexpected measurement bundle contents")
    for name in sorted(FILES):
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != manifest[name]:
            raise ValueError(f"Checksum mismatch for {name}")
    d = (
        read(root / "observations.csv", parse_dates=["timestamp"])
        .sort_values(["fruit", "timestamp"])
        .reset_index(drop=True)
    )
    if (
        d.id.isna().any()
        or not d.id.is_unique
        or d.duplicated(["fruit", "timestamp"]).any()
    ):
        raise ValueError(
            "Expected one row per fruit and time, with unique observation IDs"
        )
    if (
        d[["fruit", "timestamp", "frame_id"]].isna().any().any()
        or not d.timestamp.dt.hour.isin([9, 14]).all()
    ):
        raise ValueError("Missing identifier or invalid imaging time")
    if not (
        d.visible_pixels.eq(d.area_px2) & d.area_px2.gt(0) & d.approx_volume_px3.gt(0)
    ).all():
        raise ValueError("Use full reviewed silhouettes for the primary analysis")
    for prefix, total in [("n_", d.visible_pixels), ("nred_", d.red_pixels)]:
        cols = [prefix + z for z in ZONES]
        if (d[cols].isna() | (d[cols] < 0)).any().any() or not d[cols].sum(axis=1).eq(
            total
        ).all():
            raise ValueError("Region counts must sum to the whole-fruit count")
    for z in ZONES:
        count = d["n_" + z]
        red = d["nred_" + z]
        if red.gt(count).any():
            raise ValueError("Invalid regional red pixel count")
        d["C_" + z] = red / count.where(count.ge(30))
    d["raw_raf"] = d.red_pixels / d.visible_pixels
    d["observed_RAF_pct"] = 100 * d.raw_raf
    d["hour"] = d.timestamp.dt.hour
    g = d.groupby("fruit")
    d["gap_h"] = g.timestamp.diff().dt.total_seconds() / 3600
    d["elapsed_day"] = (
        d.timestamp - g.timestamp.transform("min")
    ).dt.total_seconds() / 86400
    d["segment"] = d.gap_h.gt(36).groupby(d.fruit).cumsum()
    d["volume_pct"] = 100 * d.approx_volume_px3 / g.approx_volume_px3.transform("max")
    # Original solver units can differ by a constant within each fruit.
    np.testing.assert_allclose(
        100 * d.volume_input / g.volume_input.transform("max"),
        d.volume_pct,
        rtol=1e-10,
        atol=1e-9,
    )
    d["area_max_pct"] = 100 * d.area_px2 / g.area_px2.transform("max")
    lo = g.area_px2.transform("min")
    d["area_minmax_pct"] = 100 * (d.area_px2 - lo) / (g.area_px2.transform("max") - lo)
    return d
