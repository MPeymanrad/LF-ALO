"""Ant Lion Optimizer (Mirjalili, 2015) and the proposed Levy-flight variant (LF-ALO).

Both share one implementation; they differ only in the step distribution of the
random walk that models ant movement:

* ``walk="uniform"``  -> original +-1 steps, X(t) = cumsum(2 r(t) - 1)  (ALO)
* ``walk="levy"``     -> Levy-stable steps (Mantegna) with a fixed exponent beta
* ``walk="levy_sched"``-> Levy steps with beta_t increasing linearly from
                          ``beta_start`` (heavy tail, exploration) to
                          ``beta_end`` (near Gaussian, exploitation)  (LF-ALO)

Every algorithm in this package returns ``(best_f, best_x, curve, nfe)`` where
``curve`` has length T+1 (best-so-far after the initial evaluation and after
each iteration).
"""
from __future__ import annotations
from math import gamma, sin, pi
import numpy as np


def _mantegna_sigma(beta: float) -> float:
    num = gamma(1 + beta) * sin(pi * beta / 2)
    den = gamma((1 + beta) / 2) * beta * 2 ** ((beta - 1) / 2)
    return (num / den) ** (1 / beta)


def _steps(rng, shape, walk, beta):
    """Random-walk increments, float32 for speed (the walk is min-max
    normalised afterwards, so scale is irrelevant)."""
    if walk == "uniform":
        return np.where(rng.random(shape, dtype=np.float32) > 0.5,
                        np.float32(1.0), np.float32(-1.0))
    u = rng.standard_normal(shape, dtype=np.float32) * np.float32(_mantegna_sigma(beta))
    v = rng.standard_normal(shape, dtype=np.float32)
    return u / (np.abs(v) ** np.float32(1.0 / beta) + np.float32(1e-30))


def _shrink_ratio(t: int, T: int) -> float:
    """Interval-shrinking ratio I (Eq. 2.10 of the original paper, as coded by the author)."""
    if t > 0.95 * T:   w = 6
    elif t > 0.9 * T:  w = 5
    elif t > 0.75 * T: w = 4
    elif t > 0.5 * T:  w = 3
    elif t > 0.1 * T:  w = 2
    else:
        return 1.0
    return 1.0 + (10.0 ** w) * (t / T)


def _walk_around(rng, anchor, lb_t, ub_t, t, T, walk, beta):
    """Random walk of every (ant, dimension) around ``anchor`` (n, d); return the
    position reached at iteration t (min-max normalised into the trap interval)."""
    n, d = anchor.shape
    # trap-centred interval [c, d_] (Eq. 2.8 / 2.9): the sign of the bounds is flipped at random
    flip_lb = (rng.random((n, 1)) < 0.5)
    flip_ub = (rng.random((n, 1)) >= 0.5)
    c = np.where(flip_lb, lb_t[None, :], -lb_t[None, :]) + anchor
    dd = np.where(flip_ub, ub_t[None, :], -ub_t[None, :]) + anchor

    cs = np.cumsum(_steps(rng, (n, d, T), walk, beta), axis=2)
    a = np.minimum(cs.min(axis=2), 0.0).astype(np.float64)
    b = np.maximum(cs.max(axis=2), 0.0).astype(np.float64)
    x_t = cs[:, :, t - 1].astype(np.float64)
    return (x_t - a) * (dd - c) / np.maximum(b - a, 1e-300) + c


def _roulette(rng, fit, n):
    """Roulette-wheel selection of an antlion for each of n ants.

    Original code uses weights 1/f (valid only for f > 0).  We shift the fitness
    so it is non-negative, which is identical to the original for f >= 0.
    """
    shifted = fit - min(0.0, fit.min())
    w = 1.0 / (shifted + 1e-300)
    w = np.where(np.isfinite(w), w, 1e300)
    p = np.cumsum(w) / np.sum(w)
    return np.minimum(np.searchsorted(p, rng.random(n)), len(fit) - 1)


def _run(fobj, lb, ub, dim, n, T, rng, walk, beta, beta_start, beta_end):
    lb = np.asarray(lb, float); ub = np.asarray(ub, float)
    antlions = lb + rng.random((n, dim)) * (ub - lb)
    fit = fobj(antlions)
    order = np.argsort(fit); antlions, fit = antlions[order], fit[order]
    elite, elite_f = antlions[0].copy(), fit[0]
    curve = np.empty(T + 1); curve[0] = elite_f
    nfe = n

    for t in range(1, T + 1):
        I = _shrink_ratio(t, T)
        lb_t, ub_t = lb / I, ub / I
        if walk == "levy_sched":
            b_t = beta_start + (beta_end - beta_start) * (t - 1) / max(T - 1, 1)
        else:
            b_t = beta
        idx = _roulette(rng, fit, n)
        ra = _walk_around(rng, antlions[idx], lb_t, ub_t, t, T, walk, b_t)
        re = _walk_around(rng, np.broadcast_to(elite, (n, dim)), lb_t, ub_t, t, T, walk, b_t)
        ants = np.clip((ra + re) / 2.0, lb, ub)
        ants_f = fobj(ants); nfe += n

        pool = np.vstack([antlions, ants]); pool_f = np.concatenate([fit, ants_f])
        order = np.argsort(pool_f)[:n]
        antlions, fit = pool[order], pool_f[order]
        if fit[0] < elite_f:
            elite, elite_f = antlions[0].copy(), fit[0]
        curve[t] = elite_f
    return elite_f, elite, curve, nfe


def alo(fobj, lb, ub, dim, n, T, rng, **_):
    """Original Ant Lion Optimizer."""
    return _run(fobj, lb, ub, dim, n, T, rng, "uniform", None, None, None)


def lf_alo(fobj, lb, ub, dim, n, T, rng, beta_start=1.2, beta_end=1.9, **_):
    """Proposed Levy-flight ALO with a linearly increasing stability index."""
    return _run(fobj, lb, ub, dim, n, T, rng, "levy_sched", None, beta_start, beta_end)


def alo_levy_fixed(fobj, lb, ub, dim, n, T, rng, beta=1.5, **_):
    """Ablation: Levy walk with a constant stability index."""
    return _run(fobj, lb, ub, dim, n, T, rng, "levy", beta, None, None)
