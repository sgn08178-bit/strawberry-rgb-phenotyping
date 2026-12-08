"""Align fitted trajectories at 10% RAF and summarize supported segments."""

import csv
import sys
from pathlib import Path

import numpy as np
from scipy.special import expit

src = Path(__file__).resolve().parents[1] / "data"
out = Path(sys.argv[1])


def read(f):
    with f.open(encoding="utf-8-sig") as h:
        return list(csv.DictReader(h))


obs = read(src / "observations.csv")
fits = read(src / "TableS2b_all_fruits.csv")


def fun(p, t):
    return 100 * p[0] * expit(p[1] * (t - p[2]))


audit = []
series = {}
stats = []
assert len(fits) == 20 and len(obs) == 1138
for r in fits:
    fid = r["fruit"]
    rows = sorted(
        [x for x in obs if x["fruit_display_id"] == fid], key=lambda x: x["timestamp"]
    )
    t, y, v = np.array(
        [
            [float(x[k]) for k in ["elapsed_day", "raw_raf", "raw_volume_approx_cm3"]]
            for x in rows
        ]
    ).T
    pr = np.array([float(r[k]) for k in ["RAF_K", "RAF_k", "RAF_t0"]])
    pv = np.array([float(r[k]) for k in ["volume_K_cm3", "volume_k", "volume_t0"]])
    t10 = pr[2] + np.log(0.1 / (pr[0] - 0.1)) / pr[1]
    j = np.searchsorted(t, t10)
    assert 0 < j < len(t) and abs(fun(pr, t10) - 10) < 1e-8
    gap = round((t[j] - t[j - 1]) * 24)
    keep = True
    assert np.isclose(v.max(), float(r["observed_volume_max_cm3"]))
    assert np.isclose(
        np.sqrt(np.mean((y - fun(pr, t) / 100) ** 2)), float(r["RAF_RMSE_fraction"])
    )
    audit.append(
        [
            fid,
            keep,
            len(t),
            t10,
            rows[j - 1]["timestamp"],
            rows[j]["timestamp"],
            gap,
            y[j - 1],
            y[j],
            fun(pv, t10) / v.max() if keep else "",
            r["volume_boundary"],
            r["RAF_K_boundary"],
        ]
    )
    series[fid] = []
    for ts in np.split(t, np.where(np.diff(t) > 1.500001)[0] + 1):
        tt = np.linspace(ts.min(), ts.max(), max(2, int(100 * (ts.max() - ts.min()))))
        series[fid].append((tt - t10, fun(pv, tt) / v.max(), fun(pr, tt)))
assert len(series) == 20
with (out / "alignment.csv").open("w", encoding="utf-8", newline="") as fp:
    w = csv.writer(fp)
    w.writerow(list(read(src / "TableS2c_alignment.csv")[0]))
    for a in audit:
        w.writerow(a + [a[6] <= 36])

# Do not interpolate across gaps longer than 36 hours.
for k in range(3):
    xx = np.arange(10, 101, 5) if k == 2 else np.arange(-10, 8)
    allv = []
    for fid, segs in series.items():
        z = np.full(len(xx), np.nan)
        for t, v, y in segs:
            X, Y = [(t, v), (t, y), (v, y)][k]
            ok = (xx >= X.min()) & (xx <= X.max())
            z[ok] = np.interp(xx[ok], X, Y)
        allv.append(z)
    arr = np.array(allv)
    n = np.isfinite(arr).sum(0)
    lo, med, hi = np.nanpercentile(arr, [25, 50, 75], axis=0)
    stats.extend([[k, x, m, *q] for x, m, q in zip(xx, n, zip(lo, med, hi))])

with (out / "Fig3_summary.csv").open("w", encoding="utf-8", newline="") as fp:
    w = csv.writer(fp)
    w.writerow(
        ["panel", "day_or_relative_volume_pct", "n_fruits", "Q1", "median", "Q3"]
    )
    for k, *rest in stats:
        w.writerow(["3" + "abc"[k], *rest])
