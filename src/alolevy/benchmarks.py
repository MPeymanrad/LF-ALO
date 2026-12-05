"""The 23 classic benchmark functions (Yao, Liu & Lin, 1999).

F1-F7 unimodal, F8-F13 multimodal (D=30), F14-F23 fixed-dimension multimodal.
Every function is vectorised: it takes X with shape (n, d) and returns (n,).
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Callable
import numpy as np


@dataclass(frozen=True)
class Benchmark:
    name: str
    func: Callable[[np.ndarray], np.ndarray]
    lb: np.ndarray
    ub: np.ndarray
    dim: int
    fmin: float          # known global minimum value
    family: str          # "unimodal" | "multimodal" | "fixed-dim"


def _u(x, a, k, m):
    return k * np.where(x > a, (x - a) ** m, 0.0) + k * np.where(x < -a, (-x - a) ** m, 0.0)


def f1(X):  return np.sum(X ** 2, axis=1)
def f2(X):  return np.sum(np.abs(X), axis=1) + np.prod(np.abs(X), axis=1)
def f3(X):  return np.sum(np.cumsum(X, axis=1) ** 2, axis=1)
def f4(X):  return np.max(np.abs(X), axis=1)
def f5(X):  return np.sum(100.0 * (X[:, 1:] - X[:, :-1] ** 2) ** 2 + (X[:, :-1] - 1.0) ** 2, axis=1)
def f6(X):  return np.sum(np.floor(X + 0.5) ** 2, axis=1)
def f7(X):
    i = np.arange(1, X.shape[1] + 1)
    return np.sum(i * X ** 4, axis=1) + np.random.random(X.shape[0])
def f8(X):  return np.sum(-X * np.sin(np.sqrt(np.abs(X))), axis=1)
def f9(X):  return np.sum(X ** 2 - 10.0 * np.cos(2 * np.pi * X) + 10.0, axis=1)
def f10(X):
    d = X.shape[1]
    return (-20.0 * np.exp(-0.2 * np.sqrt(np.sum(X ** 2, axis=1) / d))
            - np.exp(np.sum(np.cos(2 * np.pi * X), axis=1) / d) + 20.0 + np.e)
def f11(X):
    i = np.sqrt(np.arange(1, X.shape[1] + 1))
    return np.sum(X ** 2, axis=1) / 4000.0 - np.prod(np.cos(X / i), axis=1) + 1.0
def f12(X):
    d = X.shape[1]
    y = 1.0 + (X + 1.0) / 4.0
    t = (10 * np.sin(np.pi * y[:, 0]) ** 2
         + np.sum((y[:, :-1] - 1) ** 2 * (1 + 10 * np.sin(np.pi * y[:, 1:]) ** 2), axis=1)
         + (y[:, -1] - 1) ** 2)
    return (np.pi / d) * t + np.sum(_u(X, 10, 100, 4), axis=1)
def f13(X):
    t = (np.sin(3 * np.pi * X[:, 0]) ** 2
         + np.sum((X[:, :-1] - 1) ** 2 * (1 + np.sin(3 * np.pi * X[:, 1:]) ** 2), axis=1)
         + (X[:, -1] - 1) ** 2 * (1 + np.sin(2 * np.pi * X[:, -1]) ** 2))
    return 0.1 * t + np.sum(_u(X, 5, 100, 4), axis=1)

_AS = np.array([[-32, -16, 0, 16, 32] * 5, [c for c in (-32, -16, 0, 16, 32) for _ in range(5)]], float)
def f14(X):
    j = np.arange(1, 26)
    s = np.sum((X[:, :, None] - _AS[None, :, :]) ** 6, axis=1)
    return 1.0 / (1.0 / 500.0 + np.sum(1.0 / (j[None, :] + s), axis=1))

_AK = np.array([.1957, .1947, .1735, .16, .0844, .0627, .0456, .0342, .0323, .0235, .0246])
_BK = 1.0 / np.array([.25, .5, 1, 2, 4, 6, 8, 10, 12, 14, 16])
def f15(X):
    num = X[:, [0]] * (_BK ** 2 + X[:, [1]] * _BK)
    den = _BK ** 2 + X[:, [2]] * _BK + X[:, [3]]
    return np.sum((_AK - num / den) ** 2, axis=1)

def f16(X):
    x, y = X[:, 0], X[:, 1]
    return 4 * x ** 2 - 2.1 * x ** 4 + x ** 6 / 3 + x * y - 4 * y ** 2 + 4 * y ** 4
def f17(X):
    x, y = X[:, 0], X[:, 1]
    return (y - 5.1 / (4 * np.pi ** 2) * x ** 2 + 5 / np.pi * x - 6) ** 2 + 10 * (1 - 1 / (8 * np.pi)) * np.cos(x) + 10
def f18(X):
    x, y = X[:, 0], X[:, 1]
    a = 1 + (x + y + 1) ** 2 * (19 - 14 * x + 3 * x ** 2 - 14 * y + 6 * x * y + 3 * y ** 2)
    b = 30 + (2 * x - 3 * y) ** 2 * (18 - 32 * x + 12 * x ** 2 + 48 * y - 36 * x * y + 27 * y ** 2)
    return a * b

_CH = np.array([1, 1.2, 3, 3.2])
_AH3 = np.array([[3, 10, 30], [.1, 10, 35], [3, 10, 30], [.1, 10, 35]], float)
_PH3 = np.array([[.3689, .117, .2673], [.4699, .4387, .747], [.1091, .8732, .5547], [.03815, .5743, .8828]])
_AH6 = np.array([[10, 3, 17, 3.5, 1.7, 8], [.05, 10, 17, .1, 8, 14], [3, 3.5, 1.7, 10, 17, 8], [17, 8, .05, 10, .1, 14]])
_PH6 = np.array([[.1312, .1696, .5569, .0124, .8283, .5886], [.2329, .4135, .8307, .3736, .1004, .9991],
                 [.2348, .1451, .3522, .2883, .3047, .6650], [.4047, .8828, .8732, .5743, .1091, .0381]])
def _hartman(X, A, P):
    return -np.sum(_CH * np.exp(-np.sum(A[None] * (X[:, None, :] - P[None]) ** 2, axis=2)), axis=1)
def f19(X): return _hartman(X, _AH3, _PH3)
def f20(X): return _hartman(X, _AH6, _PH6)

_AS10 = np.array([[4, 4, 4, 4], [1, 1, 1, 1], [8, 8, 8, 8], [6, 6, 6, 6], [3, 7, 3, 7],
                  [2, 9, 2, 9], [5, 5, 3, 3], [8, 1, 8, 1], [6, 2, 6, 2], [7, 3.6, 7, 3.6]], float)
_CS10 = np.array([.1, .2, .2, .4, .4, .6, .3, .7, .5, .5])
def _shekel(X, m):
    d = np.sum((X[:, None, :] - _AS10[None, :m, :]) ** 2, axis=2)
    return -np.sum(1.0 / (d + _CS10[:m]), axis=1)
def f21(X): return _shekel(X, 5)
def f22(X): return _shekel(X, 7)
def f23(X): return _shekel(X, 10)


def _mk(name, fn, lo, hi, dim, fmin, fam):
    lo_a = np.full(dim, lo, float) if np.isscalar(lo) else np.asarray(lo, float)
    hi_a = np.full(dim, hi, float) if np.isscalar(hi) else np.asarray(hi, float)
    return Benchmark(name, fn, lo_a, hi_a, dim, fmin, fam)

D = 30
_REG = {
    "F1": _mk("F1", f1, -100, 100, D, 0.0, "unimodal"),
    "F2": _mk("F2", f2, -10, 10, D, 0.0, "unimodal"),
    "F3": _mk("F3", f3, -100, 100, D, 0.0, "unimodal"),
    "F4": _mk("F4", f4, -100, 100, D, 0.0, "unimodal"),
    "F5": _mk("F5", f5, -30, 30, D, 0.0, "unimodal"),
    "F6": _mk("F6", f6, -100, 100, D, 0.0, "unimodal"),
    "F7": _mk("F7", f7, -1.28, 1.28, D, 0.0, "unimodal"),
    "F8": _mk("F8", f8, -500, 500, D, -418.9829 * D, "multimodal"),
    "F9": _mk("F9", f9, -5.12, 5.12, D, 0.0, "multimodal"),
    "F10": _mk("F10", f10, -32, 32, D, 0.0, "multimodal"),
    "F11": _mk("F11", f11, -600, 600, D, 0.0, "multimodal"),
    "F12": _mk("F12", f12, -50, 50, D, 0.0, "multimodal"),
    "F13": _mk("F13", f13, -50, 50, D, 0.0, "multimodal"),
    "F14": _mk("F14", f14, -65.536, 65.536, 2, 0.998004, "fixed-dim"),
    "F15": _mk("F15", f15, -5, 5, 4, 0.000307486, "fixed-dim"),
    "F16": _mk("F16", f16, -5, 5, 2, -1.031628, "fixed-dim"),
    "F17": _mk("F17", f17, [-5, 0], [10, 15], 2, 0.397887, "fixed-dim"),
    "F18": _mk("F18", f18, -2, 2, 2, 3.0, "fixed-dim"),
    "F19": _mk("F19", f19, 0, 1, 3, -3.862782, "fixed-dim"),
    "F20": _mk("F20", f20, 0, 1, 6, -3.322368, "fixed-dim"),
    "F21": _mk("F21", f21, 0, 10, 4, -10.153200, "fixed-dim"),
    "F22": _mk("F22", f22, 0, 10, 4, -10.402941, "fixed-dim"),
    "F23": _mk("F23", f23, 0, 10, 4, -10.536443, "fixed-dim"),
}
FUNCTION_NAMES = list(_REG.keys())


def get_function(name: str) -> Benchmark:
    return _REG[name]
