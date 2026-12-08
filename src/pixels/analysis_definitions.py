"""Same-hour intervals and stage definitions."""

import numpy as np
import pandas as pd

STAGES = ["early", "middle", "late"]
ZONES = ["apex", "middle", "calyx"]
METRICS = {"area": "raw_projected_area_cm2", "volume": "raw_volume_approx_cm3"}


def intervals(d, raf="raw_raf"):
    d = d.sort_values(["fruit_id", "hour", "timestamp"]).copy()
    g = d.groupby(["fruit_id", "hour"])
    for col in ["id", "timestamp", *METRICS.values(), "raw_raf", "occlusion_reviewed"]:
        d["next_" + col] = g[col].shift(-1)
    d["lag_days"] = (d.next_timestamp - d.timestamp).dt.total_seconds() / 86400
    d["eligible_24h"] = np.isclose(d.lag_days, 1, atol=1e-8, rtol=0)
    d["stage"] = np.searchsorted([0.1, 0.7], d[raf], side="right")
    for m, col in METRICS.items():
        d[m + "_change"] = d["next_" + col] - d[col]
        d[m + "_growth"] = d[m + "_change"] / d.lag_days
        d[m + "_relative_growth"] = 100 * np.expm1(
            np.log(d["next_" + col] / d[col]) / d.lag_days
        )
        d[m + "_midpoint"] = (d["next_" + col] + d[col]) / 2
    d["exclusion_reason"] = np.where(
        d.eligible_24h,
        "included",
        np.where(
            d.next_timestamp.isna(),
            "no next same-hour observation",
            "gap not exactly24h",
        ),
    )
    return d
