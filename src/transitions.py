from pathlib import Path
import csv, statistics as st, numpy as np, sys
from datetime import datetime as dt, timedelta
from collections import Counter

data = Path(__file__).resolve().parents[1] / "data"
out = Path(sys.argv[1])


def read(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def save(name, rows):
    with (out / name).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


raw = read(data / "hsv.csv")
obs = read(data / "observations.csv")
F = sorted({r["fruit_display_id"] for r in obs})
Z = ["Apex", "Middle", "Calyx"]
P = [(0, 1), (1, 2), (0, 2)]
assert len(F) == len(set(F)) == 20 and len(obs) == 1138


def group(rows):
    d = {f: [] for f in F}
    for r in rows:
        d[r["fruit_display_id"]].append(r)
    for v in d.values():
        v.sort(key=lambda r: r["timestamp"])
    return d


R = group(obs)
V = {
    h: group([r for r in raw if r["criterion"] == h])
    for h in ["reference", "strict", "loose"]
}
for f in F:
    for h, g in V.items():
        assert [x["timestamp"] for x in g[f]] == [x["timestamp"] for x in R[f]]
    for r, s in zip(V["reference"][f], R[f]):
        for z in Z:
            assert abs(float(r["C_" + z.lower()]) - float(s["C_" + z.lower()])) < 1e-9
V.update(
    {
        h: group([r for r in obs if test(r)])
        for h, test in [
            ("09_only", lambda r: int(r["hour"]) == 9),
            ("14_only", lambda r: int(r["hour"]) == 14),
            (
                "exclude_known_occlusion",
                lambda r: r["occlusion_reviewed"].lower() != "true",
            ),
            ("unexcluded_component", lambda r: True),
        ]
    }
)


def measure(g, z, rule, variant):
    col = (
        "C_" + z.lower() + ("_unexcluded" if variant == "unexcluded_component" else "")
    )
    t, v = zip(
        *[
            (dt.fromisoformat(r["timestamp"]), float(r[col]))
            for r in g
            if r[col] not in ("", "NA", "nan") and int(r["n_" + z.lower()]) >= 30
        ]
    )
    assert len(v) >= 6 and v[0] < 0.5 and len(set(t)) == len(t)
    pair = next(
        (
            i
            for i in range(len(t) - 1)
            if min(v[i : i + 2]) >= 0.5 and t[i + 1] - t[i] <= timedelta(hours=36)
        ),
        None,
    )
    if pair is None:
        return (
            "unconfirmed crossing" if max(v) >= 0.5 else "threshold not reached",
            None,
            None,
            None,
            None,
            None,
        )
    # The confirmation pair is common to A and B. A subthreshold observation resets the run.
    lo = max(j for j in range(pair) if v[j] < 0.5)
    hi = pair if rule == "A" else lo + 1
    assert v[lo] < 0.5 <= min(v[hi : pair + 2])
    origin = dt.fromisoformat(g[0]["timestamp"])
    h = lambda k: (t[k] - origin).total_seconds() / 3600
    u = h(lo) + (0.5 - v[lo]) * (h(hi) - h(lo)) / (v[hi] - v[lo])
    return ("confirmed", h(lo), h(hi), u, str(t[pair]), str(t[pair + 1]))


def order(x):
    if any(t[1] is None for t in x):
        return "uncertain"
    if any(x[j][2] < x[i][1] for i, j in P):
        return "opposite_or_mixed"
    am, mc, ac = [x[i][2] < x[j][1] for i, j in P]
    return (
        "clear_order"
        if am and mc
        else "partial_order"
        if ac and (am or mc)
        else "uncertain"
    )


def lag(x, i, j):
    a, b = x[i], x[j]
    if a[1] is None or b[1] is None:
        return None
    return b[1] - a[2], b[2] - a[1], b[3] - a[3]


D = {}
summary = []
audit = []
for rule in ["A", "B"]:
    for h, g in V.items():
        d = D[rule, h] = {f: [measure(g[f], z, rule, h) for z in Z] for f in F}
        c = Counter(map(order, d.values()))
        for i, j in P:
            a = np.array([lag(x, i, j) for x in d.values() if lag(x, i, j) != None])
            summary.append(
                dict(
                    rule=rule,
                    scenario=h,
                    pair=Z[i] + " to " + Z[j],
                    full=c["clear_order"],
                    partial=c["partial_order"],
                    uncertain=c["uncertain"],
                    n=len(a),
                    separated=int(sum(a[:, 0] > 0)),
                    Q1_h=np.percentile(a[:, 2], 25),
                    median_h=st.median(a[:, 2]),
                    Q3_h=np.percentile(a[:, 2], 75),
                    median_lower_h=st.median(a[:, 0]),
                    median_upper_h=st.median(a[:, 1]),
                )
            )
        if h == "reference":
            print(rule, summary[-3:])
A = D["A", "reference"]
B = D["B", "reference"]
assert all(order(A[f]) == order(B[f]) for f in F)

# Create independent regional estimates from observations, not archived Table S3 values.
rows = []
for f in F:
    origin = dt.fromisoformat(R[f][0]["timestamp"])
    row = {"Fruit ID": f, "Sequence classification": order(B[f])}
    for z, a, b in zip(Z, A[f], B[f]):
        audit.append(
            dict(
                fruit=f,
                region=z,
                status=a[0],
                A_upper_h=a[2],
                B_upper_h=b[2],
                A_time_h=a[3],
                B_time_h=b[3],
                change_h=b[3] - a[3] if a[3] != None else "",
                pair_start=b[4],
                pair_end=b[5],
            )
        )
        row[z + " status"] = b[0]
        for suffix, h in zip([" below observation", " above observation"], b[1:3]):
            row[z + suffix] = (
                str(origin + timedelta(hours=h)) if h is not None else "NA"
            )
        row[z + " interpolated estimate day"] = b[3] / 24 if b[3] != None else "NA"
        row[z + " confirmation pair start"] = b[4] or "NA"
        row[z + " confirmation pair end"] = b[5] or "NA"
    for i, j in P:
        vals = lag(B[f], i, j)
        for suffix, v in zip(
            [" observed lower h", " observed upper h", " interpolated estimate h"],
            vals or ["NA"] * 3,
        ):
            row["DeltaT_" + Z[i][0] + "-" + Z[j][0] + suffix] = v
    rows.append(row)
save("regional_transitions.csv", rows)
save("transition_rule_summary.csv", summary)
save("transition_rule_audit.csv", audit)
hs = []
for h in ["loose", "strict"]:
    base = D["B", "reference"]
    alt = D["B", h]
    pairs = [(a, b) for f in F for a, b in zip(base[f], alt[f])]
    sh = [b[3] - a[3] for a, b in pairs if a[1] != None and b[1] != None]
    changes = [f for f in F if order(base[f]) != order(alt[f])]
    hs.append(
        dict(
            criterion=h,
            n_status_changes=sum(a[0] != b[0] for a, b in pairs),
            n_bracket_changes=sum(a[1:3] != b[1:3] for a, b in pairs),
            n_joint_confirmed=len(sh),
            median_interpolated_shift_hours=st.median(sh),
            max_abs_interpolated_shift_hours=max(map(abs, sh)),
            n_order_changes=len(changes),
            n_all_zone_confirmation_changes=sum(
                all(a[1] != None for a in base[f]) != all(b[1] != None for b in alt[f])
                for f in F
            ),
            changed_order_fruits=";".join(changes),
        )
    )
save("hsv_timing.csv", hs)
