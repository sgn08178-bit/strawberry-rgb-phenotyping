"""One prespecified nominal 24h stage comparison; original source is read-only.

Run availability first, then freeze. The compare command verifies frozen hashes.
No alternative durations, RAF thresholds, smoothing, tests, or model fits.
"""

from pathlib import Path
import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
import numpy as np
import pandas as pd

OUT = Path(sys.argv[2])
SOURCE = Path(__file__).resolve().parents[1] / "data/observations.csv"
STAGES = ["early", "middle", "late"]
METRICS = {"area": "raw_projected_area_cm2", "volume": "raw_volume_approx_cm3"}
CONFIG = dict(
    window_hours=24,
    same_nominal_hour=True,
    endpoints_same_stage=True,
    stage_raf_cutoffs=[0.1, 0.7],
    stage_cutoff_side="right",
    minimum_stage_observations=3,
    minimum_within_stage_intervals=3,
    main_cohort="eligible in all three original RAF stages",
    negative_changes="retained",
    gap_policy="no bridging or interpolation",
    additional_windows="none",
    inferential_tests="none",
)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(frame, name):
    pd.DataFrame(frame).to_csv(OUT / name, index=False, encoding="utf-8-sig")


def load_support():
    d = pd.read_csv(
        SOURCE,
        usecols=["id", "fruit_id", "timestamp", "hour", "raw_raf"],
        parse_dates=["timestamp"],
    )
    assert len(d) == 1138 and d.fruit_id.nunique() == 20
    assert not d.duplicated(["fruit_id", "timestamp"]).any()
    assert not d.id.duplicated().any()
    assert d.raw_raf.between(0, 1).all()
    assert d.hour.eq(d.timestamp.dt.hour).all()
    d["stage"] = np.searchsorted([0.1, 0.7], d.raw_raf, side="right")
    x = d.sort_values(["fruit_id", "hour", "timestamp"]).copy()
    g = x.groupby(["fruit_id", "hour"], sort=False)
    for col in ["id", "timestamp", "stage", "raw_raf"]:
        x["next_" + col] = g[col].shift(-1)
    x["gap_hours"] = (x.next_timestamp - x.timestamp).dt.total_seconds() / 3600
    x["fixed_24h"] = x.gap_hours.eq(24)
    x["same_stage"] = x.stage.eq(x.next_stage)
    x["included"] = x.fixed_24h & x.same_stage
    x["exclusion_reason"] = np.select(
        [x.next_timestamp.isna(), ~x.fixed_24h, ~x.same_stage],
        [
            "no next same-hour observation",
            "gap not exactly nominal 24h",
            "RAF stage changes",
        ],
        default="included",
    )
    records = []
    for fid in sorted(d.fruit_id.unique()):
        for stage, label in enumerate(STAGES):
            obs = d[(d.fruit_id == fid) & (d.stage == stage)]
            iv = x[(x.fruit_id == fid) & (x.stage == stage)]
            fixed = iv[iv.fixed_24h]
            within = iv[iv.included]
            endpoints = set(within.id) | set(within.next_id)
            eligible = len(obs) >= 3 and len(within) >= 3
            records.append(
                dict(
                    fruit_id=fid,
                    stage=stage,
                    stage_label=label,
                    n_stage_observations=len(obs),
                    n_any_endpoint_fixed_24h=len(fixed),
                    n_fixed_24h_within_stage=len(within),
                    n_unique_within_stage_endpoints=len(endpoints),
                    n_stage_crossing_fixed_24h=int((fixed.next_stage != stage).sum()),
                    eligible=eligible,
                )
            )
    a = pd.DataFrame(records)
    common = sorted(a.groupby("fruit_id").eligible.all().loc[lambda s: s].index)
    a["eligible_all_three_stages"] = a.fruit_id.isin(common)
    summary = []
    for stage, label in enumerate(STAGES):
        z = a[a.stage == stage]
        summary.append(
            dict(
                stage=stage,
                stage_label=label,
                n_observations=int(z.n_stage_observations.sum()),
                n_fruits_observed=int((z.n_stage_observations > 0).sum()),
                n_fruits_any_within_stage_interval=int(
                    (z.n_fixed_24h_within_stage > 0).sum()
                ),
                n_fixed_24h_within_stage_intervals=int(
                    z.n_fixed_24h_within_stage.sum()
                ),
                n_eligible_fruits=int(z.eligible.sum()),
                n_intervals_eligible_fruits=int(
                    z.loc[z.eligible, "n_fixed_24h_within_stage"].sum()
                ),
                n_common_three_stage_fruits=len(common),
                n_intervals_common_cohort=int(
                    z.loc[z.eligible_all_three_stages, "n_fixed_24h_within_stage"].sum()
                ),
            )
        )
    return d, x, a, pd.DataFrame(summary), common


def availability():
    assert not (OUT / "OUTCOME_COMPLETION.json").exists(), (
        "Outcomes already computed; do not refreeze."
    )
    d, x, a, summary, common = load_support()
    save(a, "availability_by_fruit_stage.csv")
    save(summary, "availability_by_stage.csv")
    save(x, "interval_selection_audit.csv")
    save(
        x.groupby(["gap_hours", "same_stage"], dropna=False)
        .size()
        .rename("n_intervals")
        .reset_index(),
        "same_hour_gap_inventory.csv",
    )
    protocol = dict(
        config=CONFIG,
        source=str(SOURCE),
        source_sha256=sha(SOURCE),
        source_rows=len(d),
        source_fruits=d.fruit_id.nunique(),
        common_fruit_ids=common,
        availability=summary.to_dict("records"),
        frozen_before_growth_outcomes=True,
        frozen_utc=datetime.now(timezone.utc).isoformat(),
        comparison_execution="pending",
        quantile_method="linear (pandas default)",
    )
    protocol["availability_sha256"] = sha(OUT / "availability_by_fruit_stage.csv")
    (OUT / "PRESPECIFIED_PROTOCOL.json").write_text(
        json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(summary.to_json(orient="records", force_ascii=False, indent=2))


def compare():
    assert not (OUT / "OUTCOME_COMPLETION.json").exists(), (
        "The one comparison is already complete."
    )
    p = json.loads((OUT / "PRESPECIFIED_PROTOCOL.json").read_text(encoding="utf-8"))
    assert p["config"] == CONFIG and p["source_sha256"] == sha(SOURCE)
    assert p["availability_sha256"] == sha(OUT / "availability_by_fruit_stage.csv")
    protocol_hash = sha(OUT / "PRESPECIFIED_PROTOCOL.json")
    _, x, a, _, common = load_support()
    assert common == p["common_fruit_ids"]
    sizes = pd.read_csv(SOURCE, usecols=["id", *METRICS.values()]).set_index("id")
    assert np.isfinite(sizes.to_numpy()).all() and (sizes > 0).all().all()
    iv = x[x.included].copy()
    rate_records = []
    for metric, col in METRICS.items():
        iv[metric + "_start"] = iv.id.map(sizes[col])
        iv[metric + "_end"] = iv.next_id.map(sizes[col])
        iv[metric + "_absolute_rate"] = iv[metric + "_end"] - iv[metric + "_start"]
        iv[metric + "_relative_rate"] = 100 * (
            iv[metric + "_end"] / iv[metric + "_start"] - 1
        )
        for row in a.to_dict("records"):
            g = iv[(iv.fruit_id == row["fruit_id"]) & (iv.stage == row["stage"])]
            rate_records.append(
                dict(
                    **row,
                    size_representation=metric,
                    absolute_rate=float(g[metric + "_absolute_rate"].median())
                    if row["eligible"]
                    else np.nan,
                    relative_rate=float(g[metric + "_relative_rate"].median())
                    if row["eligible"]
                    else np.nan,
                    n_negative_intervals=int((g[metric + "_absolute_rate"] < 0).sum()),
                    interval_gap_hours=24,
                    absolute_unit="cm2/day" if metric == "area" else "cm3/day",
                    relative_unit="%/day",
                )
            )
    r = pd.DataFrame(rate_records)
    summary = []
    for metric in METRICS:
        for stage, label in enumerate(STAGES):
            for scope in [
                "stage_eligible_fruits_descriptive",
                "same_three_stage_fruits",
            ]:
                q = r[
                    (r.size_representation == metric) & (r.stage == stage) & r.eligible
                ]
                if scope == "same_three_stage_fruits":
                    q = q[q.eligible_all_three_stages]
                for measure in ["absolute_rate", "relative_rate"]:
                    v = q[measure]
                    summary.append(
                        dict(
                            scope=scope,
                            size_representation=metric,
                            stage=stage,
                            stage_label=label,
                            measure=measure,
                            n_fruits=len(v),
                            n_intervals=int(q.n_fixed_24h_within_stage.sum()),
                            median=v.median(),
                            q25=v.quantile(0.25),
                            q75=v.quantile(0.75),
                            n_negative_fruit_medians=int((v < 0).sum()),
                            n_negative_intervals=int(q.n_negative_intervals.sum()),
                            unit=("cm2/day" if metric == "area" else "cm3/day")
                            if measure == "absolute_rate"
                            else "%/day",
                        )
                    )
    s = pd.DataFrame(summary)
    pairs, contrasts = [], []
    for metric in METRICS:
        q = r[(r.size_representation == metric) & r.eligible_all_three_stages]
        for measure in ["absolute_rate", "relative_rate"]:
            pivot = q.pivot(index="fruit_id", columns="stage", values=measure).reindex(
                columns=[0, 1, 2]
            )
            for i, j in [(0, 1), (1, 2), (0, 2)]:
                diff = pivot[j] - pivot[i]
                name = STAGES[j] + "-" + STAGES[i]
                contrasts.append(
                    dict(
                        size_representation=metric,
                        measure=measure,
                        contrast=name,
                        n_fruits=len(diff),
                        median=diff.median(),
                        q25=diff.quantile(0.25),
                        q75=diff.quantile(0.75),
                        n_positive=int((diff > 0).sum()),
                        n_negative=int((diff < 0).sum()),
                        n_zero=int((diff == 0).sum()),
                    )
                )
                for fid, value in diff.items():
                    pairs.append(
                        dict(
                            fruit_id=fid,
                            size_representation=metric,
                            measure=measure,
                            contrast=name,
                            difference=value,
                        )
                    )
    save(iv, "selected_24h_intervals_with_rates.csv")
    save(r, "fruit_stage_medians.csv")
    save(s, "fixed_window_stage_summary.csv")
    save(contrasts, "same_cohort_paired_contrasts.csv")
    save(pairs, "same_cohort_paired_differences.csv")
    main = s[s.scope == "same_three_stage_fruits"]
    completion = dict(
        source_sha256_before=p["source_sha256"],
        source_sha256_after=sha(SOURCE),
        protocol_sha256=protocol_hash,
        completed_utc=datetime.now(timezone.utc).isoformat(),
        one_prespecified_comparison_completed=True,
        common_fruit_count=len(common),
        selected_within_stage_intervals=len(iv),
        python=sys.executable,
        pandas_version=pd.__version__,
        numpy_version=np.__version__,
    )
    assert completion["source_sha256_before"] == completion["source_sha256_after"]
    (OUT / "OUTCOME_COMPLETION.json").write_text(
        json.dumps(completion, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    manifest = [
        dict(
            file=str(f),
            sha256=sha(f),
            role="source" if f == SOURCE else "new analysis output",
        )
        for f in [SOURCE, *sorted(OUT.glob("*"))]
        if f.is_file() and f.name != "manifest.csv"
    ]
    save(manifest, "manifest.csv")
    print(main.to_json(orient="records", force_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["availability", "compare"])
    parser.add_argument("destination")
    args = parser.parse_args()
    {"availability": availability, "compare": compare}[args.command]()
