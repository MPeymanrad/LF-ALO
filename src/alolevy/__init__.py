"""LF-ALO: Levy-flight Ant Lion Optimizer and baseline metaheuristics."""
from .alo import alo, lf_alo
from .baselines import pso, gwo, woa, hho
from .benchmarks import get_function, FUNCTION_NAMES

ALGORITHMS = {
    "ALO": alo,
    "LF-ALO": lf_alo,
    "PSO": pso,
    "GWO": gwo,
    "WOA": woa,
    "HHO": hho,
}

__all__ = ["ALGORITHMS", "alo", "lf_alo", "pso", "gwo", "woa", "hho",
           "get_function", "FUNCTION_NAMES"]
__version__ = "1.0.0"
