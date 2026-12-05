import numpy as np
import pytest
from alolevy import ALGORITHMS
from alolevy.benchmarks import get_function


@pytest.mark.parametrize("alg", list(ALGORITHMS))
def test_returns_valid_output(alg):
    b = get_function("F1")
    rng = np.random.default_rng(1)
    best_f, best_x, curve, nfe = ALGORITHMS[alg](b.func, b.lb, b.ub, b.dim, 10, 20, rng)
    assert curve.shape == (21,)
    assert np.all(np.diff(curve) <= 1e-12), "best-so-far curve must be non-increasing"
    assert np.all(best_x >= b.lb) and np.all(best_x <= b.ub)
    assert np.isclose(best_f, b.func(best_x[None, :])[0])
    assert nfe >= 10


@pytest.mark.parametrize("alg", list(ALGORITHMS))
def test_reproducible(alg):
    b = get_function("F9")
    r1 = ALGORITHMS[alg](b.func, b.lb, b.ub, b.dim, 10, 15, np.random.default_rng(7))
    r2 = ALGORITHMS[alg](b.func, b.lb, b.ub, b.dim, 10, 15, np.random.default_rng(7))
    assert r1[0] == r2[0]


def test_improves_over_random_search():
    b = get_function("F1")
    rng = np.random.default_rng(3)
    start = b.func(b.lb + rng.random((30, b.dim)) * (b.ub - b.lb)).min()
    best_f, *_ = ALGORITHMS["LF-ALO"](b.func, b.lb, b.ub, b.dim, 30, 100, np.random.default_rng(3))
    assert best_f < start
