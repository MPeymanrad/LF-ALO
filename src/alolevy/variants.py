"""Ablation and sensitivity variants of LF-ALO (all share the ALO core in alo.py)."""
from functools import partial
from .alo import _run


def _variant(walk, beta=None, beta_start=None, beta_end=None):
    def f(fobj, lb, ub, dim, n, T, rng, **_):
        return _run(fobj, lb, ub, dim, n, T, rng, walk, beta, beta_start, beta_end)
    return f


VARIANTS = {
    # ablation: what part of the proposal matters?
    "Levy-fixed(1.5)": _variant("levy", beta=1.5),
    "Levy-reverse(1.9->1.2)": _variant("levy_sched", beta_start=1.9, beta_end=1.2),
    # sensitivity of the stability index (constant beta)
    "Levy-fixed(0.8)": _variant("levy", beta=0.8),
    "Levy-fixed(1.2)": _variant("levy", beta=1.2),
    "Levy-fixed(1.8)": _variant("levy", beta=1.8),
}
