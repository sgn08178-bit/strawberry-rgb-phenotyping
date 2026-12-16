"""Cross-check output relationships without using published values as inputs."""

import numpy as np

from .inputs import read
from .models import names, split_dates


def check(d, out):
    def table(stem):
        return read(out / (stem + ".csv"))

    f = table("fits").set_index("id")
    h = table("holdout")
    metrics = table("models_by_fruit")
    fruit_count = d.fruit.nunique()
    assert len(metrics) == 2 * len(names) * fruit_count
    assert not metrics.duplicated(["model", "trait", "fruit"]).any()
    assert not h.duplicated(["id", "model"]).any()
    assert h.groupby("id").model.nunique().eq(len(names)).all()
    assert len(f) == len(d) and set(f.index) == set(d.id)
    assert h[["RAF_prediction_pct", "volume_prediction_pct"]].notna().all().all()
    for fid, g in d.groupby("fruit"):
        test = split_dates(g.timestamp.dt.normalize().to_numpy())
        target = h[h.fruit == fid]
        assert set(target.id) == set(g.id[test])
        zero = not g.raw_raf[~test].any()
        assert target.zero_raf_rule.eq(zero).all()
        if zero:
            assert target.RAF_prediction_pct.eq(0).all()
        for col in ["volume_fit_pct", "RAF_fit_pct"]:
            assert np.all(np.diff(f.loc[g.id, col]) >= -1e-8)
        for model, preds in target.groupby("model"):
            for trait, col, observed in [
                ("RAF", "RAF_prediction_pct", "observed_RAF_pct"),
                ("Relative volume", "volume_prediction_pct", "volume_pct"),
            ]:
                expected = g.set_index("id").loc[preds.id, observed].to_numpy()
                rmse = np.mean((preds[col].to_numpy() - expected) ** 2) ** 0.5
                row = metrics[
                    (metrics.fruit == fid)
                    & (metrics.model == model)
                    & (metrics.trait == trait)
                ]
                np.testing.assert_allclose(row.holdout_RMSE_pp.item(), rmse, atol=1e-7)
    z = table("regional_crossings")
    confirmed = z[z.status == "C"]
    assert (
        len(z) == 3 * fruit_count
        and confirmed.estimated_h.between(confirmed.lower_h, confirmed.upper_h).all()
    )
    pairs = table("regional_lags").dropna(subset=["lag_h"])
    assert pairs.resolved.eq((pairs.lower_h > 0) | (pairs.upper_h < 0)).all()
    assert np.all(pairs.lag_h >= pairs.lower_h - 1e-8) and np.all(
        pairs.lag_h <= pairs.upper_h + 1e-8
    )
    orders = table("regional_order")
    assert len(orders) == fruit_count
    intervals = table("intervals")
    assert intervals.lag_days.eq(1).all() and intervals.id.is_unique
    aligned = table("alignment_times")
    assert set(d.loc[d.aligned_day.notna(), "fruit"]) == set(
        aligned.loc[aligned.anchor_included, "fruit"]
    )
    bins = table("regional_bins_visits")
    assert not bins.duplicated(["fruit", "bin"]).any()
    return dict(
        fruits=int(fruit_count),
        observations=len(d),
        frames=int(d.frame_id.nunique()),
        fits=len(metrics),
        withheld_observations=int(h.id.nunique()),
        zero_rule_fruits=int(h[h.zero_raf_rule].fruit.nunique()),
        zero_rule_observations=int(h[h.zero_raf_rule].id.nunique()),
        aligned_fruits=int(aligned.anchor_included.sum()),
        regional_crossings=len(confirmed),
        order={k: int(v) for k, v in orders.category.value_counts().items()},
        bin_visits=len(bins),
        day_pairs=len(intervals),
        checks="passed",
    )
