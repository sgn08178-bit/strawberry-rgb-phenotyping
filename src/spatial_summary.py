from pathlib import Path
import csv
import numpy as np
import sys

out = Path(sys.argv[1])
src = Path(__file__).resolve().parents[1] / "data"


def read(p):
    with p.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


rows = read(src / "observations.csv")
ref = {r["id"]: r for r in read(src / "hsv.csv") if r["criterion"] == "reference"}
keys = ["raw_raf", "C_apex", "C_middle", "C_calyx"]


def vals(r):
    return [float(r[k]) for k in keys]


assert len(rows) == len(ref) == 1138
assert all(np.allclose(vals(r), vals(ref[r["id"]]), rtol=0, atol=1e-12) for r in rows)
npz = np.load(src / "fields.npz")
lookup = {k: i for i, k in enumerate(npz["ids"])}
assert set(lookup) == set(ref)
f = npz["binary"]
assert (
    f.shape == (1138, 160, 160)
    and np.array_equal(np.isfinite(f), npz["color_valid"])
    and set(np.unique(f[np.isfinite(f)])) == {0, 1}
)
assert np.all(np.diff(npz["z_grid"]) > 0)
ids = sorted({r["fruit_display_id"] for r in rows})
assert len(ids) == 20
bins = ["0–<20", "20–<40", "40–<60", "60–<80", "80–100"]
chosen = []
maps = []
q = []
counts = []
supports = []
for i in range(5):
    sub = [r for r in rows if min(4, int(float(r["raw_raf"]) * 5)) == i]
    group = []
    for k in ids:
        obs = [r for r in sub if r["fruit_display_id"] == k]
        if obs:
            group.append(
                min(
                    obs,
                    key=lambda r: (
                        abs(float(r["raw_raf"]) - (2 * i + 1) / 10),
                        r["timestamp"],
                    ),
                )
            )
    n = len(group)
    counts.append(n)
    chosen.extend(
        [
            [bins[i], r["fruit_display_id"], r["timestamp"], r["id"], *vals(r)]
            for r in group
        ]
    )
    Z = f[[lookup[r["id"]] for r in group]]
    support = np.isfinite(Z).sum(0)
    supports.append(support)
    maps.append(
        np.divide(
            np.nansum(Z, 0) * 100,
            support,
            out=np.full((160, 160), np.nan),
            where=support * 2 >= n,
        )
    )
    q.append(
        np.percentile(np.array([vals(r) for r in group]) * 100, [25, 50, 75], axis=0)
    )
assert (
    len(set(a[3] for a in chosen)) == len(chosen)
    and len(set(a[1] for a in chosen)) == 20
)
q = np.array(q)
with (out / "Fig5_selected_observations.csv").open(
    "w", encoding="utf-8-sig", newline=""
) as fp:
    w = csv.writer(fp)
    w.writerow(["RAF_bin_percent", "fruit", "timestamp", "id", *keys])
    w.writerows(chosen)
np.savez_compressed(
    out / "Fig5_plot_values.npz",
    red_percent=maps,
    n_valid=supports,
    n_fruit=counts,
    quartiles_percent=q,
    variables=keys,
    bins=bins,
)

obs = rows
days = np.arange(-6, 6)
series = []
for a in read(out / "alignment.csv"):
    g = [r for r in obs if r["fruit_display_id"] == a["fruit"]]
    z = np.array(
        [
            [float(r[x]) for x in ["elapsed_day", "C_apex", "C_middle", "C_calyx"]]
            for r in g
        ]
    )
    t = z[:, 0] - float(a["fitted_day10"])
    vals = []
    for d in days:
        sel = (t >= d - 0.5) & (t < d + 0.5)
        vals.append(
            np.median(z[sel, 1:] * 100, axis=0) if sel.any() else np.full(3, np.nan)
        )
    series.append(vals)
arr = np.array(series)
n = np.isfinite(arr[:, :, 0]).sum(axis=0)
q = np.nanpercentile(arr, [25, 50, 75], axis=0).transpose(1, 0, 2)
print(n)
assert len(arr) == 20 and min(n) >= 10

np.savez_compressed(
    out / "Fig5_daily_values.npz", days=days, n=n, values=arr, quartiles=q
)
