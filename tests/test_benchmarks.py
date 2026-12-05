"""Sanity checks: each benchmark must reproduce its published optimum."""
import numpy as np
import pytest
from alolevy.benchmarks import FUNCTION_NAMES, get_function

# known global minimisers
OPT_X = {
    "F8": lambda d: np.full(d, 420.9687),
    "F5": lambda d: np.ones(d),
    "F12": lambda d: -np.ones(d),
    "F13": lambda d: np.ones(d),
    "F14": lambda d: np.array([-32.0, -32.0]),
    "F15": lambda d: np.array([0.1928, 0.1908, 0.1231, 0.1358]),
    "F16": lambda d: np.array([0.08983, -0.7126]),
    "F17": lambda d: np.array([np.pi, 2.275]),
    "F18": lambda d: np.array([0.0, -1.0]),
    "F19": lambda d: np.array([0.114614, 0.555649, 0.852547]),
    "F20": lambda d: np.array([0.20169, 0.150011, 0.476874, 0.275332, 0.311652, 0.6573]),
    "F21": lambda d: np.full(d, 4.0),
    "F22": lambda d: np.full(d, 4.0),
    "F23": lambda d: np.full(d, 4.0),
}


@pytest.mark.parametrize("name", FUNCTION_NAMES)
def test_known_optimum(name):
    b = get_function(name)
    x = OPT_X.get(name, lambda d: np.zeros(d))(b.dim)[None, :]
    val = b.func(x)[0]
    if name == "F7":                      # F7 has additive noise U(0,1)
        assert 0.0 <= val <= 1.0
    else:
        assert abs(val - b.fmin) < 1e-3, (name, val, b.fmin)


@pytest.mark.parametrize("name", FUNCTION_NAMES)
def test_vectorised_shape(name):
    b = get_function(name)
    X = b.lb + np.random.default_rng(0).random((7, b.dim)) * (b.ub - b.lb)
    assert b.func(X).shape == (7,)
