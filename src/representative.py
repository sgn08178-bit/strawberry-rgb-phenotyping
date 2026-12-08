from pathlib import Path
import pandas as pd, numpy as np, sys
from scipy.special import expit
from scipy.optimize import least_squares


def logistic(t, p):
    return p[0] * expit(p[1] * (np.asarray(t) - p[2]))


def fit_ripeness(t, y):
    duration = float(t.max())
    ymax = float(y.max())
    lower = np.array([max(0.1, ymax * 0.9), 0.001, -20.0])
    upper = np.array([1.0, 3.0, duration + 30.0])
    candidates = []
    for rate in [0.08, 0.2, 0.5]:
        for frac in [0.5, 0.7, 0.85]:
            start = np.array([max(0.8, ymax), rate, duration * frac])
            fit = least_squares(
                lambda p: logistic(t, p) - y,
                np.clip(start, lower + 1e-8, upper - 1e-8),
                bounds=(lower, upper),
                loss="soft_l1",
                f_scale=0.03,
                max_nfev=20000,
            )
            if fit.success:
                candidates.append(fit)
    if not candidates:
        raise RuntimeError("Ripeness fit did not converge")
    # Preserve the legacy multistart selection by raw SSE; physical asymptote capped at 1.
    best = min(candidates, key=lambda f: np.sum((logistic(t, f.x) - y) ** 2))
    pred = logistic(t, best.x)
    ss = float(np.sum((pred - y) ** 2))
    return best.x, dict(
        rmse=float(np.sqrt(ss / len(y))),
        r2=1 - ss / float(np.sum((y - y.mean()) ** 2)),
        at_bound=bool(
            np.any(np.minimum(best.x - lower, upper - best.x) / (upper - lower) < 1e-4)
        ),
        success=bool(best.success),
    )


data = Path(__file__).resolve().parents[1] / "data"
df = pd.read_csv(data / "observations.csv")
rows = []
for fruit in ["GH2-F002", "GH5-F004"]:
    sub = df[df.fruit_display_id == fruit].sort_values("timestamp")
    p, metrics = fit_ripeness(sub.elapsed_day.to_numpy(), sub.raw_raf.to_numpy())
    print(fruit, p)
    rows.append(dict(fruit=fruit, K=p[0], k=p[1], t0=p[2]))
pd.DataFrame(rows).to_csv(Path(sys.argv[1]) / "representative.csv", index=False)
