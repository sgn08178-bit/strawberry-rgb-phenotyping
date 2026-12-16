"""Separate alignment by fitted color from conditioning on fitted volume."""

import numpy as np
import pandas as pd

from .inputs import save


def align_fruit(g, volume, color, k, rows, anchors):
    t = g.elapsed_day.to_numpy()
    if not color(t[0]) < 0.1 < color(t[-1]):
        raise ValueError("The fitted 10% RAF crossing is outside this record")
    day = k["t0"] - np.log(-np.log(0.1 / k["K"])) / k["rate"]
    j = np.searchsorted(t, day)
    gap = (t[j] - t[j - 1]) * 24
    valid = gap <= 36 + 1e-8
    fruit = g.fruit.iloc[0]
    anchors.append(
        dict(
            fruit=fruit,
            anchor_included=valid,
            t10_day=day,
            earlier_day=t[j - 1],
            later_day=t[j],
            gap_h=gap,
            earlier_RAF_pct=g.observed_RAF_pct.iloc[j - 1],
            later_RAF_pct=g.observed_RAF_pct.iloc[j],
            relative_volume_at_t10_pct=float(volume(day)) if valid else np.nan,
        )
    )
    # Preserve all actual visits in a dense grid, separately for each contiguous segment.
    pieces = []
    for _, group in g.groupby("segment"):
        x = group.elapsed_day.to_numpy()
        xs = np.unique(
            np.r_[x, np.linspace(x[0], x[-1], int(np.ceil(70 * np.ptp(x))) + 1)]
        )
        pieces.append((xs, volume(xs), 100 * color(xs)))
    for panel in ["3a", "3b", "3c"]:
        for level in range(10, 101, 5) if panel == "3c" else range(-10, 8):
            if panel == "3c":
                hits = [
                    np.interp(level, v, r)
                    for x, v, r in pieces
                    if len(x) > 1 and v.min() <= level <= v.max()
                ]
                if len(hits) > 1:
                    raise ValueError("Ambiguous volume crossing across a gap")
                value = hits[0] if hits else np.nan
            else:
                tx = day + level
                available = valid and any(x[0] <= tx <= x[-1] for x, _, _ in pieces)
                value = (
                    float(volume(tx) if panel == "3a" else 100 * color(tx))
                    if available
                    else np.nan
                )
            rows.append([fruit, panel, level, value])
    return t - day if valid else np.full(len(t), np.nan)


def summarize_aligned(rows, anchors, out):
    ref = pd.DataFrame(rows, columns=["fruit", "panel", "level", "value_pct"])
    summary = []
    for (panel, x), group in ref.groupby(["panel", "level"]):
        a = group.value_pct.dropna()
        q = np.percentile(a, [25, 50, 75]) if len(a) >= 10 else [np.nan] * 3
        summary.append([panel, x, len(a), *q])
    save(ref, out / "alignment_values.csv")
    save(pd.DataFrame(anchors), out / "alignment_times.csv")
    save(
        pd.DataFrame(summary, columns=["panel", "level", "n", "Q1", "median", "Q3"]),
        out / "alignment_summary.csv",
    )
