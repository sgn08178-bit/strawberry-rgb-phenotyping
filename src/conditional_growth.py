"""Adjusted, matched and within-stage comparisons of changes over 24 hours."""

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.stats import t as student_t

from .inputs import save
from .pixels.analysis_definitions import METRICS, STAGES, intervals


def ci(v):
    v = np.asarray(v, float)
    rng = np.random.default_rng(20260915)
    return (
        np.quantile(np.median(rng.choice(v, (4000, len(v))), axis=1), [0.025, 0.975])
        if len(v) >= 5
        else [np.nan, np.nan]
    )


def design(d, col, form="log_quad", fruit=True):
    x = d[col].to_numpy()
    x = np.log(x) if form == "log_quad" else x
    x = (x - x.mean()) / x.std()
    X = pd.get_dummies(
        d[["fruit_id", "hour"] if fruit else ["hour"]].astype(str),
        drop_first=True,
        dtype=float,
    ).reset_index(drop=True)
    X["size"] = x
    if form == "log_quad":
        X["size2"] = x * x
    X.insert(0, "const", 1.0)
    return X


def matching(d, metric):
    col = METRICS[metric]
    rows = []
    support = []
    for a, b in [(0, 1), (1, 2), (0, 2)]:
        for (fid, hour), g in d.groupby(["fruit_id", "hour"]):
            left = g[g.stage == a].sort_values("id")

            right = g[g.stage == b].sort_values("id")

            if left.empty or right.empty:
                continue

            dist = np.abs(
                np.log(left[col].to_numpy()[:, None] / right[col].to_numpy()[None, :])
            )

            valid = (dist <= np.log1p(0.1) + 1e-12) & (
                right.timestamp.to_numpy()[None, :] > left.timestamp.to_numpy()[:, None]
            )

            lo = max(left[col].min(), right[col].min())

            hi = min(left[col].max(), right[col].max())

            support.append(
                dict(
                    size_representation=metric,
                    contrast=f"{STAGES[b]}-{STAGES[a]}",
                    fruit_id=fid,
                    hour=hour,
                    earlier_min=left[col].min(),
                    earlier_max=left[col].max(),
                    later_min=right[col].min(),
                    later_max=right[col].max(),
                    overlap_low=lo,
                    overlap_high=hi,
                    has_exact_overlap=hi >= lo,
                    earlier_within_overlap=int(left[col].between(lo, hi).sum())
                    if hi >= lo
                    else 0,
                    later_within_overlap=int(right[col].between(lo, hi).sum())
                    if hi >= lo
                    else 0,
                    earlier_candidates=int(valid.any(axis=1).sum()),
                    later_candidates=int(valid.any(axis=0).sum()),
                )
            )

            ii, jj = linear_sum_assignment(np.where(valid, dist, 1000.0))

            for i, j in zip(ii, jj):
                if not valid[i, j]:
                    continue

                left_row = left.iloc[i]

                r = right.iloc[j]

                rows.append(
                    dict(
                        size_representation=metric,
                        contrast=f"{STAGES[b]}-{STAGES[a]}",
                        fruit_id=fid,
                        hour=hour,
                        earlier_id=left_row.id,
                        later_id=r.id,
                        earlier_size=left_row[col],
                        later_size=r[col],
                        size_ratio=float(np.exp(dist[i, j])),
                        earlier_growth=left_row[metric + "_growth"],
                        later_growth=r[metric + "_growth"],
                        difference=r[metric + "_growth"] - left_row[metric + "_growth"],
                    )
                )
    return pd.DataFrame(rows), pd.DataFrame(support)


def run(raw, out):
    d = raw[
        ["id", "fruit", "timestamp", "hour", "raw_raf", "occlusion_reviewed"]
    ].rename(columns={"fruit": "fruit_id"})
    for c, x in zip(METRICS.values(), ["area_px2", "approx_volume_px3"]):
        d[c] = raw[x] * 100 / raw.groupby("fruit")[x].transform("max")
    iv = intervals(d)
    iv = iv[iv.eligible_24h].reset_index(drop=True)
    fits = []
    effects = []
    for metric, col in METRICS.items():
        x = np.log(iv[col].to_numpy())

        x = (x - x.mean()) / x.std()

        dummy = pd.get_dummies(
            iv[["fruit_id", "hour"]].astype(str), drop_first=True, dtype=float
        ).to_numpy()

        X = np.column_stack([np.ones(len(iv)), dummy, x, x * x])

        Y = np.column_stack([X, iv.stage.eq(1), iv.stage.eq(2)])

        y = iv[metric + "_growth"].to_numpy()

        beta = np.linalg.lstsq(Y, y, rcond=None)[0]

        res = y - Y @ beta

        base_res = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]

        sst = np.sum((y - y.mean()) ** 2)

        fit = dict(
            size_representation=metric,
            n_intervals=len(iv),
            n_fruits=iv.fruit_id.nunique(),
            base_r2=1 - np.sum(base_res**2) / sst,
            full_r2=1 - np.sum(res**2) / sst,
            base_rmse=np.sqrt(np.mean(base_res**2)),
            full_rmse=np.sqrt(np.mean(res**2)),
        )

        fit["delta_r2"] = fit["full_r2"] - fit["base_r2"]

        fits.append(fit)

        bread = np.linalg.pinv(Y.T @ Y)

        scores = np.array(
            [
                Y[iv.fruit_id.eq(fid)].T @ res[iv.fruit_id.eq(fid)]
                for fid in iv.fruit_id.unique()
            ]
        )

        nf = iv.fruit_id.nunique()

        cov = (
            bread
            @ (scores.T @ scores)
            @ bread
            * (nf / (nf - 1))
            * ((len(iv) - 1) / (len(iv) - Y.shape[1]))
        )

        crit = student_t.ppf(0.975, nf - 1)

        for contrast, c1, c2 in [
            ("intermediate-early", 1, 0),
            ("late-intermediate", -1, 1),
            ("late-early", 0, 1),
        ]:
            v = np.zeros(Y.shape[1])

            v[-2:] = [c1, c2]

            effect = v @ beta

            se = np.sqrt(v @ cov @ v)

            effects.append(
                dict(
                    size_representation=metric,
                    contrast=contrast,
                    effect=effect,
                    ci_low=effect - crit * se,
                    ci_high=effect + crit * se,
                    p_value=2 * student_t.sf(abs(effect / se), nf - 1),
                )
            )
    fit = pd.DataFrame(fits)
    effect = pd.DataFrame(effects)
    growth = []
    diagnostics = []
    for metric, col in METRICS.items():
        pairs, _ = matching(iv, metric)
        save(pairs, out / (metric + "_pairs.csv"))

        for contrast, vector in [
            ("intermediate-early", [1, 0]),
            ("late-intermediate", [-1, 1]),
            ("late-early", [0, 1]),
        ]:
            g = pairs[pairs.contrast.eq(contrast)]

            per = g.groupby("fruit_id").difference.median()

            lo, hi = ci(per)

            growth.append(
                dict(
                    size_representation=metric,
                    contrast=contrast,
                    n_pairs=len(g),
                    n_fruits=len(per),
                    estimate=per.median(),
                    ci_low=lo,
                    ci_high=hi,
                    positive_fruits=int((per > 0).sum()),
                )
            )

            if g.empty:
                continue

            subset = iv[iv.id.isin(set(g.earlier_id) | set(g.later_id))].reset_index(
                drop=True
            )

            A = design(subset, col)

            A["later_stage"] = (subset.stage == subset.stage.max()).astype(float)

            valid = np.linalg.matrix_rank(A) == A.shape[1] and len(subset) > A.shape[1]

            restricted = (
                np.linalg.lstsq(A, subset[metric + "_growth"], rcond=None)[0][-1]
                if valid
                else np.nan
            )

            all_iv = iv[iv.fruit_id.isin(per.index)].reset_index(drop=True)

            Z = design(all_iv, col)

            Z["stage_intermediate"] = all_iv.stage.eq(1).astype(float)

            Z["stage_late"] = all_iv.stage.eq(2).astype(float)

            broad = (
                np.array(vector)
                @ np.linalg.lstsq(Z, all_iv[metric + "_growth"], rcond=None)[0][-2:]
            )

            diagnostics.append(
                dict(
                    size_representation=metric,
                    contrast=contrast,
                    n_matched_fruits=len(per),
                    n_matched_observations=len(subset),
                    support_model_identifiable=valid,
                    restricted_support_OLS_effect=restricted,
                    matched_fruits_all_intervals_effect=broad,
                    restricted_support_condition_number=float(np.linalg.cond(A)),
                )
            )
    assert not iv.duplicated("id").any()
    iv["within"] = iv.stage == np.searchsorted(
        [0.1, 0.7], iv.next_raw_raf, side="right"
    )
    iv["stage_name"] = iv.stage.map({0: "early", 1: "intermediate", 2: "late"})
    d["stage"] = np.searchsorted([0.1, 0.7], d.raw_raf, side="right")
    outcomes = []
    for f, g in d.groupby("fruit_id"):
        for j, name in enumerate(["early", "intermediate", "late"]):
            s = iv[(iv.fruit_id == f) & iv.within & (iv.stage == j)]
            n = (g.stage == j).sum()
            ok = n >= 3 and len(s) >= 3
            item = dict(fruit=f, stage=name, n_obs=n, n_pairs=len(s), eligible=ok)
            for var in METRICS:
                for key, suf in [("growth", "pp"), ("relative_growth", "pct")]:
                    item[var + "_" + suf] = (
                        s[var + "_" + key].median() if ok else np.nan
                    )
            outcomes.append(item)
    s6 = pd.DataFrame(outcomes)
    s6["included"] = s6.groupby("fruit").eligible.transform("all")
    save(s6, out / "stage_coverage.csv")
    save(
        iv.drop(columns=["occlusion_reviewed"], errors="ignore"), out / "intervals.csv"
    )
    for file, frame in zip(
        ["growth_fit", "growth_contrasts", "growth_matches", "growth_support"],
        [fit, effect, pd.DataFrame(growth), pd.DataFrame(diagnostics)],
    ):
        save(frame, out / (file + ".csv"))
    summaries = []
    for nm, g in s6[s6.included].groupby("stage", sort=False):
        for trait in ["area", "volume"]:
            row = dict(stage=nm, trait=trait, n=len(g), intervals=g.n_pairs.sum())
            for suf in ["pp", "pct"]:
                row[suf + "_Q1"], row[suf + "_median"], row[suf + "_Q3"] = (
                    np.percentile(g[trait + "_" + suf], [25, 50, 75])
                )
            summaries.append(row)
    save(pd.DataFrame(summaries), out / "within_stage.csv")
