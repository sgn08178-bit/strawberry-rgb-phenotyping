"""Cubic smoothing and penalized splines with conditional effective degrees of freedom."""

import numpy as np
from scipy.interpolate import BSpline, make_smoothing_spline
from scipy.linalg import eigh, null_space, solve
from scipy.optimize import nnls

grid = 10.0 ** np.arange(-7, 7.001, 0.1)


def gcv(y, Z, e):
    # S_lambda = Z diag(1/(1+lambda*e)) Z.T, columns of Z are orthonormal.
    coeff = Z.T @ y
    h = 1 / (1 + grid[:, None] * e)
    rss = ((1 - h) ** 2) @ (coeff**2) + np.sum((y - Z @ coeff) ** 2)
    edf = h.sum(axis=1)
    score = rss * len(y) / (len(y) - edf) ** 2
    j = score.argmin()
    return grid[j], edf[j], Z @ (coeff * h[j])


def holdout_smoothing(t, y):
    n = len(t)
    d = np.diff(t)
    Q = np.zeros((n, n - 2))
    j = np.arange(n - 2)
    Q[j, j] = 1 / d[:-1]
    Q[j + 1, j] = -1 / d[:-1] - 1 / d[1:]
    Q[j + 2, j] = 1 / d[1:]
    R = (
        np.diag((d[1:] + d[:-1]) / 3)
        + np.diag(d[1:-1] / 6, 1)
        + np.diag(d[1:-1] / 6, -1)
    )
    penalty = Q @ solve(R, Q.T, assume_a="pos")
    e, Z = eigh(penalty)
    e[:2] = 0
    assert e[2] > 0
    lam, df, yhat = gcv(y, Z, e)
    fun = make_smoothing_spline(t, y, lam=lam)
    assert np.max(abs(fun(t) - yhat)) < 1e-5
    return fun, {"lambda": lam, "edf": df}


def holdout_penalized(t, y):
    # Gaussian additive model with identity link. One cubic P-spline of elapsed time.
    m = 10
    knots = t.min() + np.arange(-3, m + 1) * np.ptp(t) / (m - 3)
    B = BSpline(knots, np.eye(m), 3)
    X = B(t)
    G = X.T @ X
    D = np.diff(np.eye(m), axis=0, n=2)
    e, U = eigh(D.T @ D, G)
    e[:2] = 0
    assert e[2] > 0
    Z = X @ U
    lam, df, yhat = gcv(y, Z, e)
    beta = solve(G + lam * (D.T @ D), X.T @ y, assume_a="pos")
    assert np.max(abs(X @ beta - yhat)) < 1e-5
    return BSpline(knots, beta, 3), {"lambda": lam, "edf": df}


def monotone_volume(t, y):
    m = 10
    knots = t.min() + np.arange(-3, m + 1) * np.ptp(t) / (m - 3)
    basis = BSpline(knots, np.eye(m), 3, extrapolate=False)
    X = basis(t)
    C = np.tril(np.ones((m, m)))
    C[:, 1:] -= (X[0] @ C[:, 1:])[None, :]
    A = X @ C
    P = np.diff(C, n=2, axis=0)
    rhs = np.r_[y, np.zeros(m - 2)]
    best = np.inf
    for lam in grid:
        Z = np.vstack([A, np.sqrt(lam) * P])
        theta, _ = nnls(Z, rhs, maxiter=1000)
        free = theta > 1.0e-10
        Q = np.linalg.qr(Z[:, free], mode="reduced")[0]
        edf = np.sum(Q[: len(t)] ** 2)
        resid = A @ theta - y
        score = len(t) * (resid @ resid) / (len(t) - edf) ** 2
        if score < best:
            best = score
            f = BSpline(knots, C @ theta, 3, extrapolate=False)
            info = dict(
                penalty=lam,
                edf=edf,
                gcv=score,
                pooled_differences=int((~free[1:]).sum()),
                zero_start=not free[0],
            )
    xx = np.linspace(t[0], t[-1], 2000)
    assert (
        np.min(np.diff(f.c)) >= -1e-10
        and np.min(f(xx)) >= -1.0e-9
        and np.min(f.derivative()(xx)) >= -1.0e-9
    )
    return f, info


def solve_capped(Z, rhs, end):
    # With monotone coefficients the end point is the maximum.
    theta, _ = nnls(Z, rhs, maxiter=1000)
    if end @ theta <= 1.0:
        return theta, False
    # Solve on the boundary (end @ theta == 1), with nonnegative increments.
    theta /= end @ theta
    free = theta > 1e-12
    for i in range(100):
        a = end[free]
        z = Z[:, free]
        N = null_space(a[None, :])
        center = a / (a @ a)
        candidate = np.zeros_like(theta)
        candidate[free] = (
            center + N @ np.linalg.lstsq(z @ N, rhs - z @ center, rcond=None)[0]
        )
        neg = (candidate < -1e-11) & free
        if neg.any():
            step = np.min(theta[neg] / (theta[neg] - candidate[neg]))
            theta += step * (candidate - theta)
            theta[theta < 1e-11] = 0
            free = theta > 0
            continue
        theta = np.maximum(candidate, 0)
        grad = Z.T @ (Z @ theta - rhs)
        mu = -(grad[free] @ a) / (a @ a)
        red = grad + mu * end
        if (~free).any() and min(red[~free]) < -1e-9:
            free[np.argmin(np.where(free, np.inf, red))] = True
        else:
            assert (
                mu > -1e-7
                and abs(end @ theta - 1) < 1.0e-8
                and np.max(np.abs(red[free])) < 1e-6
            )
            return theta, True
    raise ArithmeticError("active set did not converge")


def fit_raf(t, y, m=10):
    knots = t.min() + np.arange(-3, m + 1) * np.ptp(t) / (m - 3)
    B = BSpline(knots, np.eye(m), 3, extrapolate=False)
    X = B(t)
    C = np.tril(np.ones((m, m)))
    C[:, 1:] -= X[0] @ C[:, 1:]
    A = X @ C
    D = np.diff(C, n=2, axis=0)
    rhs = np.r_[y, np.zeros(m - 2)]
    best = np.inf
    for lam in grid:
        Z = np.vstack((A, np.sqrt(lam) * D))
        theta, bound = solve_capped(Z, rhs, A[-1])
        free = theta > 1e-10
        H = Z[:, free]
        if bound:
            H = H @ null_space(A[-1, free][None, :])
        edf = np.sum(np.linalg.qr(H, mode="reduced")[0][: len(t)] ** 2)
        res = A @ theta - y
        score = len(t) * (res @ res) / (len(t) - edf) ** 2
        if score < best:
            best = score
            f = BSpline(knots, C @ theta, 3, extrapolate=False)
            meta = dict(basis=m, penalty=lam, edf=edf, gcv=score, upper_active=bound)
    xx = np.linspace(t[0], t[-1], 3001)
    assert (
        f(xx).min() > -1e-8
        and f(xx).max() < 1 + 1e-8
        and f.derivative()(xx).min() > -1e-8
    )
    return f, meta


def smoother(t, y, m):
    n = len(t)
    if m == "Smoothing spline":
        d = np.diff(t)
        idx = np.arange(n - 2)
        Q = np.zeros((n, n - 2))
        Q[idx, idx] = 1 / d[:-1]
        Q[idx + 1, idx] = -1 / d[:-1] - 1 / d[1:]
        Q[idx + 2, idx] = 1 / d[1:]
        R = (
            np.diag((d[1:] + d[:-1]) / 3)
            + np.diag(d[1:-1] / 6, 1)
            + np.diag(d[1:-1] / 6, -1)
        )
        X = np.eye(n)
        P = Q @ solve(R, Q.T, assume_a="pos")
    else:
        knots = t[0] + np.arange(-3, 11) * np.ptp(t) / 7
        basis = BSpline(knots, np.eye(10), 3)
        X = basis(t)
        D = np.diff(np.eye(10), 2, axis=0)
        P = D.T @ D

    e, U = eigh(P, X.T @ X)
    e[:2] = 0.0
    assert e[2] > 0
    Z = X @ U
    W = 1 / (1 + grid[:, None] * e)
    estimates = (W * (Z.T @ y)) @ Z.T
    edfs = W.sum(axis=1)
    scores = n * np.sum((estimates - y) ** 2, axis=1) / (n - edfs) ** 2
    j = scores.argmin()
    pred = estimates[j]
    edf = edfs[j]
    # Separate check of the selected penalized least squares normal equations
    H = X @ solve(X.T @ X + grid[j] * P, X.T, assume_a="pos")
    assert np.allclose(pred, H @ y, atol=2e-5) and np.isclose(
        edf, np.trace(H), atol=2e-5
    )
    return pred, edf, dict(penalty=grid[j], gcv=scores[j])


def gauss_pspline(t, y, m):
    # Solve the augmented least squares problem by QR.
    knots = t[0] + np.arange(-3, m + 1) * np.ptp(t) / (m - 3)
    X = BSpline(knots, np.eye(m), 3)(t)
    D = np.diff(np.eye(m), n=2, axis=0)
    best = np.inf
    for lam in grid:
        Z = np.vstack([X, np.sqrt(lam) * D])
        Q, R = np.linalg.qr(Z, mode="reduced")
        Q = Q[: len(t)]
        ed = np.sum(Q * Q)
        err = y - Q @ (Q.T @ y)
        score = len(y) * (err @ err) / (len(y) - ed) ** 2
        if score < best:
            best = score
            chosen = (
                BSpline(knots, np.linalg.solve(R, Q.T @ y), 3),
                ed,
                dict(penalty=lam, gcv=score),
            )
    if m == 10:
        pred, df, meta = smoother(t, y, "Unconstrained P-spline")
        assert (
            np.allclose(pred, chosen[0](t), atol=1.0e-7)
            and abs(df - chosen[1]) < 1.0e-5
        )
    return chosen
