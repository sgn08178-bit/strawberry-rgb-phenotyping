"""Fruit-specific fits and forward holdouts. Report both responses in percentage points."""

import numpy as np
import pandas as pd
from scipy.interpolate import make_smoothing_spline
from scipy.optimize import least_squares
from scipy.special import expit

from . import splines
from .alignment import align_fruit, summarize_aligned
from .inputs import save

names = [
    "Logistic",
    "Gompertz",
    "Smoothing spline",
    "Unconstrained P-spline",
    "Monotone P-spline",
]


def volume_sigmoid(t, y, m, s):
    # K is expressed in percent of observed maximum. s transforms the bounds into the same units as y.

    lo = np.array([0.3 * s, 0.001, -30.0])
    hi = np.array([3 * s, 2.0, max(1.0, t[-1]) + 40.0])

    def mean(p):
        z = p[1] * (t - p[2])
        return p[0] * (
            expit(z) if m == "Logistic" else np.exp(-np.exp(-np.clip(z, -20, 20)))
        )

    best = None
    ok = 0
    for rate in (0.05, 0.15, 0.4):
        for frac in (0.3, 0.5, 0.7):
            p = np.clip([max(s, 100.0), rate, t[-1] * frac], lo + 1e-8, hi - 1e-8)
            res = least_squares(
                lambda x: mean(x) - y,
                p,
                bounds=(lo, hi),
                loss="linear",
                xtol=1e-12,
                ftol=1e-12,
                gtol=1e-12,
                max_nfev=20000,
            )
            if not res.success:
                continue
            ok += 1
            if best is None or res.cost < best.cost:
                best = res
    assert best is not None
    k, b, t0 = best.x
    flag = np.minimum(best.x - lo, hi - best.x) / (hi - lo) < 1e-4
    return (
        mean(best.x),
        3.0,
        dict(
            K_pct=k,
            k_day=b,
            t0_day=t0,
            K_lower_pct=lo[0],
            K_upper_pct=hi[0],
            K_boundary=flag[0],
            other_boundary=any(flag[1:]),
            converged_starts=ok,
        ),
    )


def raf_sigmoid(t, y, name):
    # RAF-specific range and time bounds.
    end = t[-1]
    lo = np.array([0.0, 0.0, -end])
    hi = np.array([1.0, 20.0, 2 * end])
    center = t[np.argmin(abs(y - y.max() / 2))]

    def fun(x, b):
        z = b[1] * (x - b[2])
        return b[0] * (
            expit(z) if name == names[0] else np.exp(-np.exp(np.clip(-z, -60.0, 60.0)))
        )

    opts = []
    for k in [0.35, 1.0, 3.0]:
        for offset in [-1.0, 0.0, 1.0]:
            init = [min(0.999, max(0.3, y.max())), k, center + offset]
            sol = least_squares(
                lambda b: fun(t, b) - y,
                init,
                bounds=(lo, hi),
                loss="linear",
                max_nfev=20000,
                ftol=1e-12,
                xtol=1e-12,
                gtol=1e-12,
            )
            if sol.success:
                opts.append(sol)
    best = min(opts, key=lambda a: a.cost)
    p = best.x
    return (
        lambda x: fun(x, p),
        3.0,
        dict(
            K=p[0],
            rate=p[1],
            t0=p[2],
            converged_starts=len(opts),
            boundary=bool(np.min(np.minimum(p - lo, hi - p) / (hi - lo)) < 1e-4),
        ),
    )


def fit_raf(t, y, model):
    if model in names[:2]:
        return raf_sigmoid(t, y, model)
    if model == names[2]:
        _, edf, meta = splines.smoother(t, y, model)
        return make_smoothing_spline(t, y, lam=meta["penalty"]), edf, meta
    if model == names[3]:
        return splines.gauss_pspline(t, y, 10)
    curve, meta = splines.fit_raf(t, y)
    return curve, meta["edf"], meta


def extrapolate(curve, t, x):
    return curve(t[-1]) + (x - t[-1]) * curve.derivative()(t[-1])


def predict_raf(t, y, x, model):
    # No identifiable timing or rate when every training observation is zero.
    if np.max(y) == 0:
        return np.zeros(len(x))
    curve, _, _ = fit_raf(t, y, model)
    return curve(x) if model in names[:2] else extrapolate(curve, t, x)


def predict_volume(t, y, x, model, scale):
    if model in names[:2]:
        norm = 100 / y.max()
        _, _, p = volume_sigmoid(t, y * norm, model, scale * norm)
        z = p["k_day"] * (x - p["t0_day"])
        return (
            p["K_pct"]
            * (expit(z) if model == names[0] else np.exp(-np.exp(-np.clip(z, -20, 20))))
            / norm
        )
    fitter = {
        names[2]: splines.holdout_smoothing,
        names[3]: splines.holdout_penalized,
        names[4]: splines.monotone_volume,
    }[model]
    curve, _ = fitter(t, y / scale)
    return scale * extrapolate(curve, t, x)


def split_dates(dates):
    unique = np.unique(dates)
    test = dates >= unique[int(0.8 * len(unique))]
    if (~test).sum() < 10:
        raise ValueError("Too few training observations for the ten-basis fit")
    return test


def compare(trait, fruit, model, y, fitted, edf, held, pred):
    residual = y - fitted
    n = len(y)
    rss = residual @ residual
    p = edf + 1
    if not rss > 0:
        raise ValueError("Gaussian criteria require a positive residual sum of squares")
    aic = n * (1 + np.log(2 * np.pi * rss / n)) + 2 * p
    aicc = aic + 2 * p * (p + 1) / (n - p - 1) if n > p + 1 else np.nan
    return dict(
        trait=trait,
        fruit=fruit,
        model=model,
        n=n,
        n_test=len(held),
        edf=edf,
        AIC=aic,
        AICc=aicc,
        R2=1 - rss / np.sum((y - y.mean()) ** 2),
        RMSE_pp=np.sqrt(rss / n),
        MAE_pp=np.mean(abs(residual)),
        holdout_RMSE_pp=np.sqrt(np.mean((held - pred) ** 2)),
        holdout_MAE_pp=np.mean(abs(held - pred)),
    )


def run(d, out):
    comparison = []
    tests = []
    params = []
    anchors = []
    contrib = []
    d = d.copy()
    for i, (fid, g) in enumerate(d.groupby("fruit"), 1):
        if i == 1 or i % 5 == 0:
            print("Fitting fruit", i, "of", d.fruit.nunique(), flush=True)
        t = g.elapsed_day.to_numpy()
        dates = g.timestamp.dt.normalize().to_numpy()
        test = split_dates(dates)
        train = ~test
        last = np.timedelta64(2, "D")
        v = g.volume_input.to_numpy()
        # The preliminary estimate sets sigmoid bounds only.
        s = (
            100
            * g.preliminary_volume[dates >= dates.max() - last].median()
            / g.approx_volume_px3.max()
        )
        train_scale = np.median(v[train & (dates >= dates[train].max() - last)])
        y = 100 * v / v.max()
        raf = g.raw_raf.to_numpy()
        volume, meta = splines.monotone_volume(t, g.volume_pct.to_numpy())
        for model in names:
            if model in names[:2]:
                vf, vd, _ = volume_sigmoid(t, y, model, s)
            elif model == names[4]:
                vf, vd = volume(t), meta["edf"]
            else:
                vf, vd, _ = splines.smoother(t, y, model)
            if model in names[:2]:
                # Training normalization factors cancel. Preserve the study's operation order.
                pct = v / v.max() * 100
                tail = train & (dates >= dates[train].max() - last)
                vp = predict_volume(
                    t[train], pct[train], t[test], model, np.median(pct[tail])
                )
            else:
                vp = (
                    predict_volume(t[train], v[train], t[test], model, train_scale)
                    * 100
                    / v.max()
                )
            color, rd, info = fit_raf(t, raf, model)
            rp = 100 * predict_raf(t[train], raf[train], t[test], model)
            comparison.append(
                compare("Relative volume", fid, model, y, vf, vd, y[test], vp)
            )
            comparison.append(
                compare(
                    "RAF",
                    fid,
                    model,
                    100 * raf,
                    100 * color(t),
                    rd,
                    100 * raf[test],
                    rp,
                )
            )
            for key, ph, pr in zip(g.id[test], vp, rp):
                tests.append(
                    dict(
                        fruit=fid,
                        id=key,
                        model=model,
                        volume_prediction_pct=ph,
                        RAF_prediction_pct=pr,
                        zero_raf_rule=not raf[train].any(),
                    )
                )
            if model == names[1]:
                d.loc[g.index, "aligned_day"] = align_fruit(
                    g, volume, color, info, contrib, anchors
                )
                d.loc[g.index, "RAF_fit_pct"] = 100 * color(t)
                d.loc[g.index, "volume_fit_pct"] = volume(t)
                params.append(
                    dict(
                        fruit=fid,
                        n=len(t),
                        D_days=t[-1],
                        lambda_volume=meta["penalty"],
                        edf_volume=meta["edf"],
                        K=info["K"],
                        k_per_day=info["rate"],
                        t0_day=info["t0"],
                        **{"b" + str(j): x for j, x in enumerate(volume.c)},
                    )
                )
    results = pd.DataFrame(comparison)
    save(pd.DataFrame(params), out / "coefficients.csv")
    save(pd.DataFrame(tests), out / "holdout.csv")
    save(
        d[
            [
                "fruit",
                "id",
                "timestamp",
                "elapsed_day",
                "aligned_day",
                "segment",
                "volume_pct",
                "volume_fit_pct",
                "observed_RAF_pct",
                "RAF_fit_pct",
            ]
        ],
        out / "fits.csv",
    )
    summarize_aligned(contrib, anchors, out)

    summary = []
    for trait, g in results.groupby("trait", sort=False):
        for key in ["AIC", "AICc"]:
            common = g.groupby("fruit")[key].transform("count").eq(5)
            delta = (g[key] - g.groupby("fruit")[key].transform("min")).where(common)
            results.loc[g.index, "delta_" + key] = delta
        sub = results.loc[g.index]
        ties = sub[sub.delta_AICc < 1e-6].fruit.value_counts()
        for model, h in sub.groupby("model", sort=False):
            win = h[h.delta_AICc < 1e-6].fruit
            summary.append(
                dict(
                    trait=trait,
                    model=model,
                    n=len(h),
                    n_aicc=h.delta_AICc.count(),
                    rmse=h.RMSE_pp.median(),
                    mae=h.MAE_pp.median(),
                    R2=h.R2.median(),
                    holdout=h.holdout_RMSE_pp.median(),
                    delta_AIC=h.delta_AIC.median(),
                    delta_AICc=h.delta_AICc.median(),
                    wins=len(win),
                    tied=sum(ties.loc[win] > 1),
                )
            )
    summary = pd.DataFrame(summary)
    save(results, out / "models_by_fruit.csv")
    save(summary, out / "models.csv")
    return d
