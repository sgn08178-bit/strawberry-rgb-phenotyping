from pathlib import Path
import csv, json
import numpy as np
from scipy.optimize import least_squares
from scipy.special import expit
import sys
import scipy, platform

out = Path(sys.argv[1])
print(platform.python_version(), np.__version__, scipy.__version__)
sup = Path(__file__).resolve().parents[1] / "data"


def read(p):
    with p.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


obs = read(sup / "observations.csv")
fits = {
    r["Fruit ID"]: r
    for r in read(sup / "TableS2_empirical_volume_models.csv")
    if r["Model"] == "Logistic"
}
rep = {
    r["fruit"]: np.array([float(r[k]) for k in ["K", "k", "t0"]])
    for r in read(out / "representative.csv")
}


def fun(p, t):
    return p[0] * expit(p[1] * (t - p[2]))


def fit(t, y):
    center = t[np.argmin(abs(y - y.max() / 2))]
    low = [0.0, 0.0, -t[-1]]
    high = [1.0, 20.0, 2 * t[-1]]
    cand = []
    for k in [0.35, 1.0, 3.0]:
        for offset in [-1, 0, 1]:
            sol = least_squares(
                lambda p: fun(p, t) - y,
                [min(0.999, max(0.3, y.max())), k, center + offset],
                bounds=(low, high),
                loss="soft_l1",
                f_scale=0.03,
                max_nfev=4000,
                ftol=1e-12,
                xtol=1e-12,
                gtol=1e-12,
            )
            if sol.success:
                cand.append(sol)
    best = min(cand, key=lambda s: s.fun @ s.fun)
    return best.x, np.isclose(best.x, high, atol=1.0e-5) | np.isclose(
        best.x, low, atol=1.0e-5
    )


audit = []
for fid, r in fits.items():
    rows = sorted(
        [x for x in obs if x["fruit_display_id"] == fid], key=lambda x: x["timestamp"]
    )
    t, y, v = np.array(
        [
            [float(x[k]) for k in ["elapsed_day", "raw_raf", "raw_volume_approx_cm3"]]
            for x in rows
        ]
    ).T
    assert len(t) == int(r["N observations"]) and (np.diff(t) > 0).all()
    pv = np.array(json.loads(r["Parameter values"]))
    pv[0] *= float(r["Normalization scale cm3"])
    vrmse = np.mean((fun(pv, t) - v) ** 2) ** 0.5
    pr, b = fit(t, y)
    if fid in rep:
        err = np.max(abs(fun(pr, t) - fun(rep[fid], t)))
        print("check", fid, err)
        assert err < 0.0001
        pr = rep[
            fid
        ]  # Fig. 2 estimates are independently refitted by representative.py.
    rmse = np.mean((fun(pr, t) - y) ** 2) ** 0.5
    print(
        fid,
        np.round(pr, 3),
        round(rmse, 3),
        b.any(),
        round(vrmse - float(r["Fit RMSE"]), 5),
        round(fun(pv, t[-1]) / v.max(), 2),
    )
    audit.append(
        [
            fid,
            len(t),
            *pv,
            r["Boundary warning"],
            v.max(),
            vrmse,
            *pr,
            *b,
            rmse,
            "recalculated",
        ]
    )
assert len(audit) == 20 and sum(a[1] for a in audit) == 1138
with (out / "Fig3_fit_checks.csv").open("w", encoding="utf-8-sig", newline="") as f:
    w = csv.writer(f)
    w.writerow(
        "fruit n volume_K_cm3 volume_k volume_t0 volume_boundary observed_volume_max_cm3 volume_RMSE_cm3 RAF_K RAF_k RAF_t0 RAF_K_boundary RAF_k_boundary RAF_t0_boundary RAF_RMSE_fraction RAF_parameters".split()
    )
    w.writerows(audit)
