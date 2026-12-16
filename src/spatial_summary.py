"""Within-fruit coverage, regional summaries and red-pixel frequencies."""

import numpy as np
import pandas as pd

from .inputs import ZONES, save


def run(d, root, out):
    d = d.copy()
    by = d.groupby("fruit")
    info = by.agg(
        start=("timestamp", "min"),
        end=("timestamp", "max"),
        n=("id", "size"),
        morn=("hour", lambda s: (s == 9).sum()),
        aft=("hour", lambda s: (s == 14).sum()),
        longest=("gap_h", "max"),
        n_long=("gap_h", lambda s: (s > 36).sum()),
        duration=("elapsed_day", "max"),
        area_first=("area_max_pct", "first"),
        area_last=("area_max_pct", "last"),
        vol_first=("volume_pct", "first"),
        vol_last=("volume_pct", "last"),
        RAF_first=("observed_RAF_pct", "first"),
        RAF_last=("observed_RAF_pct", "last"),
        area_first_px=("area_px2", "first"),
        area_last_px=("area_px2", "last"),
        max_area=("area_px2", "max"),
        max_vol=("approx_volume_px3", "max"),
    ).reset_index()
    assert (info.n == info.morn + info.aft).all()
    save(info, out / "coverage.csv")

    cols = [
        "fruit",
        "id",
        "timestamp",
        "elapsed_day",
        "area_px2",
        "approx_volume_px3",
        "area_minmax_pct",
        "area_max_pct",
        "volume_pct",
        "red_pixels",
        "visible_pixels",
        "raw_raf",
        "n_apex",
        "n_middle",
        "n_calyx",
        "nred_apex",
        "nred_middle",
        "nred_calyx",
        "C_apex",
        "C_middle",
        "C_calyx",
    ]
    blocks = d.assign(block=d.fruit.str.split("-").str[0]).groupby("block")
    counts = blocks.agg(
        frames=("frame_id", "nunique"),
        fruits=("fruit", "nunique"),
        observations=("id", "size"),
        morning=("hour", lambda x: (x == 9).sum()),
        afternoon=("hour", lambda x: (x == 14).sum()),
    )
    save(counts.reset_index(), out / "blocks.csv")
    near = d.loc[d.raw_raf.between(0.47, 0.53)].copy()
    near["dist"] = (near.raw_raf - 0.50).abs()
    near = near.sort_values(["fruit", "dist", "timestamp"]).drop_duplicates("fruit")

    save(near[cols], out / "near_half.csv")
    ds = d.dropna(subset=["aligned_day"]).copy()
    ds["day"] = np.floor(ds.aligned_day + 0.5).astype(int)
    ds = ds.loc[ds.day.between(-6, 5)]

    names = ["C_" + z for z in ZONES]
    q = ds.groupby(["fruit", "day"])[names].median().reset_index()
    assert q[names].notna().all().all()
    save(q, out / "daily_per_fruit.csv")
    daily = []
    qs = []
    for k, g in q.groupby("day"):
        vv = np.percentile(g[names].to_numpy() * 100, [25, 50, 75], axis=0)
        qs.append(vv)
        daily.append(
            dict(
                day=k,
                n=len(g),
                **{
                    z + "_" + u: vv[i, j]
                    for i, u in enumerate(["Q1", "median", "Q3"])
                    for j, z in enumerate(ZONES)
                },
            )
        )
    save(pd.DataFrame(daily), out / "daily.csv")

    np.savez_compressed(
        out / "daily_values.npz",
        days=np.array([r["day"] for r in daily]),
        quartiles=np.array(qs),
    )

    d["bin"] = np.minimum(4, (5 * d.raw_raf).astype(int))
    d["dist"] = (d.raw_raf - (2 * d.bin + 1) / 10).abs()
    ds = d.sort_values(["bin", "fruit", "dist", "timestamp"]).drop_duplicates(
        ["bin", "fruit"]
    )
    assert not ds[names].isna().any().any()
    save(ds[["bin"] + cols], out / "regional_bins_visits.csv")
    with np.load(root / "fields.npz") as ff:
        zfields = dict(zip(ff["ids"], ff["binary"]))
    reds = []
    counts = []
    assert set(zfields) == set(d.id)
    BINS = ["0–<20", "20–<40", "40–<60", "60–<80", "80–100"]
    qs = []
    ns = []
    red = []
    st = []
    for k, g in ds.groupby("bin"):
        n = len(g)
        block = np.stack([zfields[j] for j in g.id])
        num = np.nansum(block, axis=0)
        den = np.isfinite(block).sum(axis=0)
        reds.append(num.astype(int))
        counts.append(den.astype(int))
        p = np.divide(
            num * 100, den, out=np.full(num.shape, np.nan), where=den * 2 >= n
        )
        qq = np.percentile(
            g[["raw_raf"] + names].to_numpy() * 100, [25, 50, 75], axis=0
        )
        st.append(
            dict(
                bin=BINS[k],
                n=n,
                **{
                    z + "_" + u: qq[i, j]
                    for i, u in enumerate(["Q1", "median", "Q3"])
                    for j, z in enumerate(["whole"] + ZONES)
                },
            )
        )
        qs.append(qq)
        ns.append(n)
        red.append(p)
    np.savez_compressed(
        out / "regional_fields.npz",
        n_red=reds,
        n_valid=counts,
        n_fruit=ns,
        bins=BINS,
        red_percent=red,
        quartiles_percent=qs,
    )

    save(pd.DataFrame(st), out / "regional_bins.csv")
