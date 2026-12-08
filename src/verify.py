"""Check computed values against the saved manuscript tables, never update references."""

from pathlib import Path
import numpy as np
import pandas as pd
import sys, json

out = Path(sys.argv[1])
root = Path(__file__).resolve().parents[1]
data = root / "data"
checks = {}


def compare(name, ref, keys, current=None, reference=None, tol=1e-7):
    a = pd.read_csv(out / name) if current is None else current
    b = pd.read_csv(data / ref) if reference is None else reference
    a = a.set_index(keys, verify_integrity=True).sort_index()
    b = b.set_index(keys, verify_integrity=True).sort_index()
    pd.testing.assert_index_equal(a.index, b.index)
    shared = a.columns.intersection(b.columns)
    assert len(shared) > 0
    for c in shared:
        try:
            pd.testing.assert_series_equal(
                a[c], b[c], check_dtype=False, check_exact=False, atol=tol, rtol=1e-8
            )
        except AssertionError as e:
            raise ValueError(f"{name}: {c}: {e}") from e
    checks[name] = dict(rows=len(a), verified_columns=len(shared))


compare("regional_transitions.csv", "TableS3_transition_intervals.csv", ["Fruit ID"])
compare(
    "transition_rule_summary.csv",
    "transition_rule_summary.csv",
    ["rule", "scenario", "pair"],
)
compare("transition_rule_audit.csv", "transition_rule_audit.csv", ["fruit", "region"])
compare("hsv_timing.csv", "TableS4b_current_HSV_timing.csv", ["criterion"])
stage = pd.read_csv(out / "fixed_window_stage_summary.csv")
stage = stage.loc[stage.scope == "same_three_stage_fruits"].copy()
assert len(stage) == 12 and (stage.n_fruits == 9).all()
compare(
    "fixed_window_stage_summary.csv",
    "TableS6_stage_summary.csv",
    ["size_representation", "stage", "measure"],
    current=stage,
)
for name, table in [
    ("model_fit_rebuilt.csv", "TableS5A_model_fit.csv"),
    ("model_effects_rebuilt.csv", "TableS5B_stage_contrasts.csv"),
    ("matched.csv", "TableS5C_direct_matching.csv"),
    ("support.csv", "TableS5D_observation_support.csv"),
]:
    compare(
        name, table, ["size_representation"] + ([] if "S5A" in table else ["contrast"])
    )
if (out / "Fig3_fit_checks.csv").exists():
    compare("Fig3_fit_checks.csv", "TableS2b_all_fruits.csv", ["fruit"], tol=1e-8)
else:
    checks["RAF_refit"] = "not requested"
compare("alignment.csv", "TableS2c_alignment.csv", ["fruit"])
compare(
    "Fig3_summary.csv",
    "TableS2c_Fig3_summary.csv",
    ["panel", "day_or_relative_volume_pct"],
)
compare("Fig5_selected_observations.csv", "TableS7_selected_visits.csv", ["id"])
a = np.load(out / "Fig5_daily_values.npz")
b = np.load(out / "Fig5_plot_values.npz")
s7 = pd.read_csv(data / "TableS7_regional_RAF.csv")
for part, vals, n, levels in [
    ("A", a["quartiles"], a["n"], a["days"]),
    ("B", b["quartiles_percent"][:, :, 1:], b["n_fruit"], b["bins"]),
]:
    ref = s7.loc[s7.table_part == part]
    assert ref.iloc[:, 1].astype(str).tolist() == list(map(str, levels))
    np.testing.assert_array_equal(n, ref.n_fruits)
    np.testing.assert_allclose(
        vals.transpose(0, 2, 1).reshape(len(ref), 9), ref.iloc[:, 3:], atol=1e-7
    )
    checks["S7" + part] = len(ref)
(out / "validation.json").write_text(
    json.dumps(dict(table_checks="PASS", details=checks), indent=2), encoding="utf-8"
)
