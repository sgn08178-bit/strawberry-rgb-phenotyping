"""Estimate regional transitions from observed intervals independently of model fitting."""

import numpy as np
import pandas as pd

from .inputs import ZONES, read, save

PAIRS = [(0, 1), (1, 2), (0, 2)]


def region(d, z, mode="B"):
    """The confirming pair is at most 36 h apart. The crossing interval may be longer."""
    if mode not in {"A", "B"}:
        raise ValueError("Unknown upper-bound rule")
    pos = d["n_" + z].ge(30) & d["C_" + z].notna()
    a = d.loc[pos]
    tm = a.timestamp.to_numpy()
    hour = np.array((tm - np.datetime64(d.timestamp.iloc[0])) / np.timedelta64(1, "h"))
    vals = a["C_" + z].to_numpy()
    above = vals >= 0.50
    rec = dict(
        fruit=d.fruit.iloc[0],
        region=z,
        first=d.timestamp.iloc[0],
        valid=len(a),
        lower_h=np.nan,
        upper_h=np.nan,
        estimated_h=np.nan,
        lower_time=pd.NaT,
        upper_time=pd.NaT,
        estimate_time=pd.NaT,
        confirmed_at=pd.NaT,
        pair_start=pd.NaT,
    )
    if len(a) < 6:
        rec["status"] = "I"
    elif above[0]:
        rec["status"] = "L"
    elif not above.any():
        rec["status"] = "NR"
    else:
        hits = np.where(above[1:] & above[:-1] & (np.diff(hour) <= 36.0 + 1.0e-10))[0]
        if not len(hits):
            rec["status"] = "U"
        else:
            i = hits[0]
            lo = np.where(~above[:i])[0][-1]
            hi = lo + 1 if mode == "B" else i
            t = hour[lo] + (0.5 - vals[lo]) * (hour[hi] - hour[lo]) / (
                vals[hi] - vals[lo]
            )
            assert np.all(above[hi : i + 2]) and hour[lo] <= t <= hour[hi]
            rec.update(
                status="C",
                lower_h=hour[lo],
                upper_h=hour[hi],
                estimated_h=t,
                lower_time=tm[lo],
                upper_time=tm[hi],
                estimate_time=rec["first"] + pd.Timedelta(hours=t),
                confirmed_at=tm[i + 1],
                pair_start=tm[i],
            )
    return rec


def summarize(d, setting):
    orders = []
    zones = []
    differences = []
    for f, g in d.groupby("fruit"):
        g = g.sort_values("timestamp")
        x = [region(g, z, "A" if setting == "pair_start" else "B") for z in ZONES]
        zones.extend(x)
        sep = []
        for i, j in PAIRS:
            first, second = x[i], x[j]
            lo = second["lower_h"] - first["upper_h"]
            hi = second["upper_h"] - first["lower_h"]
            lag = second["estimated_h"] - first["estimated_h"]
            flag = (
                "unavailable"
                if np.isnan(lag)
                else "first earlier"
                if lo > 0
                else "second earlier"
                if hi < 0
                else "touching"
                if lo == 0 or hi == 0
                else "overlap"
            )
            if np.isfinite(lag):
                assert lo - 1e-8 <= lag <= hi + 1e-8
            differences.append(
                dict(
                    fruit=f,
                    pair=ZONES[i][0].upper() + "-" + ZONES[j][0].upper(),
                    lower_h=lo,
                    upper_h=hi,
                    lag_h=lag,
                    status=flag,
                    resolved=lo > 0 or hi < 0,
                )
            )
            sep.append(flag)
        a, m, c = sep
        category = "uncertain"
        if "unavailable" not in sep:
            if "second earlier" in sep:
                category = "opposite_or_mixed"
            elif a == m == "first earlier":
                category = "clear_order"
            elif c == "first earlier" and "first earlier" in (a, m):
                category = "partial_order"
        orders.append(
            dict(
                fruit=f,
                apex=x[0]["status"],
                middle=x[1]["status"],
                calyx=x[2]["status"],
                category=category,
                all_three="unavailable" not in sep,
            )
        )
    z, p, o = map(pd.DataFrame, (zones, differences, orders))
    allsum = []
    for pair, gr in p.groupby("pair", sort=False):
        eligible = gr.dropna(subset=["lag_h"])
        q1, med, q3 = (
            np.percentile(eligible.lag_h, [25, 50, 75])
            if len(eligible)
            else (np.nan,) * 3
        )
        allsum.append(
            dict(
                setting=setting,
                pair=pair,
                nfruit=len(o),
                nobs=len(d),
                complete=o.category.eq("clear_order").sum(),
                partial=o.category.eq("partial_order").sum(),
                uncertain=o.category.eq("uncertain").sum(),
                opposite=o.category.eq("opposite_or_mixed").sum(),
                n=len(eligible),
                earlier=(gr.lower_h > 0).sum(),
                reverse=(gr.upper_h < 0).sum(),
                touch=gr.status.eq("touching").sum(),
                overlap=gr.status.eq("overlap").sum(),
                over19=(gr.lower_h > 19).sum(),
                Q1=q1,
                median=med,
                Q3=q3,
                L=eligible.lower_h.median(),
                U=eligible.upper_h.median(),
                min=eligible.lag_h.min(),
                max=eligible.lag_h.max(),
            )
        )
    for q in z, p, o:
        q["setting"] = setting
    return z, p, o, pd.DataFrame(allsum)


def scenario(data, updates, columns):
    """Apply only observations with alternate pixel measurements, including missing RAF."""
    other = data.copy()
    if not updates.id.is_unique or not updates.id.isin(data.id).all():
        raise ValueError("Invalid sensitivity observation keys")
    use = other.id.isin(updates.id)
    changed = updates.set_index("id").loc[other.loc[use, "id"]]
    for target, source in columns.items():
        other.loc[use, target] = changed[source].to_numpy()
    return other


def run(d, root, out):
    h = read(root / "thresholds.csv")
    e = read(root / "exclusions.csv")
    shared = read(root / "unshared.csv")
    if set(h.id) != set(d.id) or set(e.id) != set(d.loc[d.occlusion_reviewed, "id"]):
        raise ValueError("Sensitivity observations disagree with the review flags")
    alt = scenario(d, e, {k: k for k in ["raw_raf"] + ["C_" + z for z in ZONES]})

    def other(source):
        return scenario(d, h, {"C_" + z: source + "_G_" + z for z in ZONES})

    unshared = scenario(d, shared, {"C_" + z: z + "_reduced" for z in ZONES})
    groups = {
        "reference": d,
        "09:00": d[d.hour == 9],
        "14:00": d[d.hour == 14],
        "strict": other("strict"),
        "loose": other("loose"),
        "exclusion": alt,
        "omit_edge": d[~d.touches_image_edge],
        "pair_start": d,
    }
    groups["omit_shared"] = unshared
    r = [summarize(v, k) for k, v in groups.items()]
    allz, allp, allo, allr = [pd.concat(a, ignore_index=True) for a in zip(*r)]

    def comp(z, p, o, s):
        ref, _, oo, _ = r[0]
        both = (z.status == "C") & (ref.status == "C")
        # Refer to the same calendar time, even if a schedule starts later.
        diff = ((z.estimate_time - ref.estimate_time).dt.total_seconds() / 3600)[both]
        np.testing.assert_allclose(
            diff,
            (
                (z["first"] - ref["first"]).dt.total_seconds() / 3600
                + z.estimated_h
                - ref.estimated_h
            )[both],
            atol=1e-7,
            rtol=0,
        )
        changed = (z.status != ref.status) | (
            (ref.lower_time != z.lower_time) | (ref.upper_time != z.upper_time)
        ) & both
        changed_class = o.category != oo.category
        return dict(
            setting=z.setting.iloc[0],
            common=int(both.sum()),
            status_diff=int((z.status != ref.status).sum()),
            bracket_diff=int((changed & both).sum()),
            any_diff=int(changed.sum()),
            t_diff=int(abs(diff).gt(0.00001).sum()),
            fruit_t_diff=z.loc[diff[abs(diff) > 0.00001].index, "fruit"].nunique(),
            class_diff=int(changed_class.sum()),
            retained_full=(
                (o.category == "clear_order") & (oo.category == "clear_order")
            ).sum(),
            median_shift=diff.median(),
            min_shift=diff.min(),
            max_shift=diff.max(),
        )

    cc = pd.DataFrame([comp(*item) for item in r])

    for table, stem in zip(
        [allz, allp, allo, allr, cc],
        ["crossings", "lags", "order", "summary", "changes"],
    ):
        save(table, out / ("sensitivity_" + stem + ".csv"))
        if stem != "changes":
            ref = table.loc[table.setting == "reference"].drop(columns="setting")
            save(ref, out / ("regional_" + stem + ".csv"))
    e["max_whole_pp"] = e[["erode_whole_pp", "dilate_whole_pp"]].abs().max(axis=1)
    e["G_pct"] = 100 * d.set_index("id").loc[e.id, "raw_raf"].to_numpy()
    e["after_exclusion_pct"] = 100 * e.raw_raf
    e["pixels_removed"] = e.excluded_pixels
    e["fruit"] = d.set_index("id").loc[e.id, "fruit"].to_numpy()
    save(e, out / "occlusion.csv")
    m = read(root / "perturbations.csv").merge(
        d[["id", "fruit"]], on="id", validate="one_to_one"
    )
    checks = []
    for setting in ["reference", "strict", "loose"]:
        delta = 100 * (m[setting + "_G_apex"] - m[setting + "_G_calyx"])
        med = delta.groupby(m.fruit).median()
        checks.append(
            dict(
                setting=setting,
                visits=len(m),
                fruits=len(med),
                positive_fruits=int((med > 0).sum()),
                median_pp=med.median(),
                rotation_pp=m.rotation_pp.median(),
                erosion_pp=m.erosion_pp.median(),
            )
        )
    save(pd.DataFrame(checks), out / "perturbation_summary.csv")
