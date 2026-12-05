"""Baseline metaheuristics: PSO, GWO, WOA, HHO (vectorised, NumPy).

All functions share the signature of ``alolevy.alo.alo`` and return
``(best_f, best_x, curve, nfe)``.  ``curve`` has length T+1; entry k is the
best-so-far after ``n*(k+1)`` function evaluations, so algorithms that spend a
different number of evaluations per iteration (HHO) are compared at equal NFE.
"""
from __future__ import annotations
from math import gamma, sin, pi
import numpy as np


def _init(fobj, lb, ub, dim, n, rng):
    lb = np.asarray(lb, float); ub = np.asarray(ub, float)
    X = lb + rng.random((n, dim)) * (ub - lb)
    return lb, ub, X, fobj(X)


# --------------------------------------------------------------------------- PSO
def pso(fobj, lb, ub, dim, n, T, rng, w_max=0.9, w_min=0.4, c1=2.0, c2=2.0, vmax_frac=0.2, **_):
    lb, ub, X, f = _init(fobj, lb, ub, dim, n, rng)
    vmax = vmax_frac * (ub - lb)
    V = np.zeros_like(X)
    pbest, pbest_f = X.copy(), f.copy()
    g = np.argmin(f); gbest, gbest_f = X[g].copy(), f[g]
    curve = np.empty(T + 1); curve[0] = gbest_f
    for t in range(1, T + 1):
        w = w_max - (w_max - w_min) * (t - 1) / max(T - 1, 1)
        V = (w * V + c1 * rng.random((n, dim)) * (pbest - X)
             + c2 * rng.random((n, dim)) * (gbest - X))
        V = np.clip(V, -vmax, vmax)
        X = np.clip(X + V, lb, ub)
        f = fobj(X)
        better = f < pbest_f
        pbest[better], pbest_f[better] = X[better], f[better]
        g = np.argmin(pbest_f)
        if pbest_f[g] < gbest_f:
            gbest, gbest_f = pbest[g].copy(), pbest_f[g]
        curve[t] = gbest_f
    return gbest_f, gbest, curve, n * (T + 1)


# --------------------------------------------------------------------------- GWO
def gwo(fobj, lb, ub, dim, n, T, rng, **_):
    lb, ub, X, f = _init(fobj, lb, ub, dim, n, rng)
    order = np.argsort(f)[:3]
    leaders, leaders_f = X[order].copy(), f[order].copy()
    curve = np.empty(T + 1); curve[0] = leaders_f[0]
    for t in range(1, T + 1):
        a = 2.0 * (1 - (t - 1) / T)
        Xn = np.zeros_like(X)
        for k in range(3):
            A = 2 * a * rng.random((n, dim)) - a
            C = 2 * rng.random((n, dim))
            Xn += leaders[k] - A * np.abs(C * leaders[k] - X)
        X = np.clip(Xn / 3.0, lb, ub)
        f = fobj(X)
        pool = np.vstack([X, leaders]); pool_f = np.concatenate([f, leaders_f])
        order = np.argsort(pool_f)[:3]          # alpha, beta, delta = three best seen so far
        leaders, leaders_f = pool[order].copy(), pool_f[order].copy()
        curve[t] = leaders_f[0]
    return leaders_f[0], leaders[0], curve, n * (T + 1)


# --------------------------------------------------------------------------- WOA
def woa(fobj, lb, ub, dim, n, T, rng, b=1.0, **_):
    lb, ub, X, f = _init(fobj, lb, ub, dim, n, rng)
    g = np.argmin(f); best, best_f = X[g].copy(), f[g]
    curve = np.empty(T + 1); curve[0] = best_f
    for t in range(1, T + 1):
        a = 2.0 - 2.0 * (t - 1) / T
        a2 = -1.0 - (t - 1) / T
        r1, r2 = rng.random((n, 1)), rng.random((n, 1))
        A = 2 * a * r1 - a
        C = 2 * r2
        l = (a2 - 1) * rng.random((n, 1)) + 1
        p = rng.random((n, 1))
        rand_idx = rng.integers(0, n, n)
        Xr = X[rand_idx]
        leader = np.where(np.abs(A) >= 1, Xr, best[None, :])
        encircle = leader - A * np.abs(C * leader - X)
        spiral = np.abs(best[None, :] - X) * np.exp(b * l) * np.cos(2 * pi * l) + best[None, :]
        X = np.clip(np.where(p < 0.5, encircle, spiral), lb, ub)
        f = fobj(X)
        g = np.argmin(f)
        if f[g] < best_f:
            best, best_f = X[g].copy(), f[g]
        curve[t] = best_f
    return best_f, best, curve, n * (T + 1)


# --------------------------------------------------------------------------- HHO
def _levy(rng, shape, beta=1.5):
    sigma = (gamma(1 + beta) * sin(pi * beta / 2)
             / (gamma((1 + beta) / 2) * beta * 2 ** ((beta - 1) / 2))) ** (1 / beta)
    u = rng.standard_normal(shape) * sigma
    v = rng.standard_normal(shape)
    return 0.01 * u / np.abs(v) ** (1 / beta)


def hho(fobj, lb, ub, dim, n, T, rng, **_):
    """Harris Hawks Optimization (Heidari et al., 2019).  Runs until the budget
    n*(T+1) evaluations is exhausted (progressive-dive phases cost extra evaluations)."""
    lb, ub, X, f = _init(fobj, lb, ub, dim, n, rng)
    budget = n * (T + 1)
    nfe = n
    g = np.argmin(f); rabbit, rabbit_f = X[g].copy(), f[g]
    hist_nfe, hist_best = [nfe], [rabbit_f]
    t = 0
    while nfe < budget and t < 10 * T:
        t += 1
        E0 = 2 * rng.random((n, 1)) - 1
        E = 2 * E0 * (1 - min(t, T) / T)
        absE = np.abs(E)
        q = rng.random((n, 1)); r = rng.random((n, 1))
        rr = X[rng.integers(0, n, n)]
        Xnew = X.copy()

        # exploration |E| >= 1
        ex = (absE >= 1).ravel()
        if ex.any():
            r1, r2, r3, r4 = (rng.random((n, 1)) for _ in range(4))
            mean = X.mean(axis=0)
            a1 = rr - r1 * np.abs(rr - 2 * r2 * X)
            a2 = (rabbit - mean) - r3 * (lb + r4 * (ub - lb))
            Xnew[ex] = np.where(q < 0.5, a1, a2)[ex]

        J = 2 * (1 - rng.random((n, 1)))
        dX = rabbit - X
        soft = ((r >= 0.5) & (absE >= 0.5) & (absE < 1)).ravel()
        hard = ((r >= 0.5) & (absE < 0.5)).ravel()
        dive_s = ((r < 0.5) & (absE >= 0.5) & (absE < 1)).ravel()
        dive_h = ((r < 0.5) & (absE < 0.5)).ravel()
        Xnew[soft] = (dX - E * np.abs(J * rabbit - X))[soft]
        Xnew[hard] = (rabbit - E * np.abs(dX))[hard]

        extra = 0
        dive = dive_s | dive_h
        if dive.any():
            mean = X.mean(axis=0)
            Y = np.where(dive_s[:, None], rabbit - E * np.abs(J * rabbit - X),
                         rabbit - E * np.abs(J * rabbit - mean))
            Y = np.clip(Y, lb, ub)
            Z = np.clip(Y + rng.random((n, dim)) * _levy(rng, (n, dim)), lb, ub)
            idx = np.where(dive)[0]
            fy, fz = fobj(Y[idx]), fobj(Z[idx])
            extra = 2 * len(idx)
            fcur = f[idx]
            choose_y = fy < fcur
            choose_z = (~choose_y) & (fz < fcur)
            sel = np.where(choose_y[:, None], Y[idx], np.where(choose_z[:, None], Z[idx], X[idx]))
            Xnew[idx] = sel
            f_dive = np.where(choose_y, fy, np.where(choose_z, fz, fcur))

        Xnew = np.clip(Xnew, lb, ub)
        nondive = ~dive
        f_new = f.copy()
        if nondive.any():
            f_new[nondive] = fobj(Xnew[nondive])
            extra += int(nondive.sum())
        if dive.any():
            f_new[idx] = f_dive                 # reuse the values already computed (no extra NFE)
        X, f = Xnew, f_new
        nfe += extra
        g = np.argmin(f)
        if f[g] < rabbit_f:
            rabbit, rabbit_f = X[g].copy(), f[g]
        hist_nfe.append(nfe); hist_best.append(rabbit_f)

    hist_nfe = np.asarray(hist_nfe); hist_best = np.asarray(hist_best)
    grid = n * (np.arange(T + 1) + 1)
    pos = np.clip(np.searchsorted(hist_nfe, grid, side="right") - 1, 0, len(hist_best) - 1)
    curve = np.minimum.accumulate(hist_best[pos])
    return rabbit_f, rabbit, curve, nfe
