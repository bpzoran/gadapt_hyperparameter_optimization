"""
Reference optima of the benchmark functions that have no known optimum (the trigonometric ones): the best value found by many
runs of SciPy differential evolution with a large population and no evaluation limit worth speaking of. They are written to
reference_optima.json, which is shipped with the package; run

    python -m gadapt_hpo reference

to compute them again. The gap of a GAdapt run on these functions is a gap to the best known value (it is clipped at the floor
if GAdapt does better).
"""
from __future__ import annotations

import json
import math

import numpy as np
from scipy.optimize import differential_evolution

from gadapt_hpo.benchmarks.registry import BENCHMARKS, REFERENCE_OPTIMA_PATH

FUNCTIONS_WITHOUT_KNOWN_OPTIMUM = ("separated_trig_arithmetic", "highly_coupled_trigonometric", "moderately_coupled_trigonometric")


def _safe(function):
    def wrapped(x):
        try:
            value = float(function(x))
        except (ArithmeticError, ValueError):  # a pole or a domain error of the function: not a minimum
            return 1e12
        return value if math.isfinite(value) else 1e12
    return wrapped


def compute_reference_optimum(key: str, restarts: int = 12) -> tuple[float, list[float]]:
    benchmark = BENCHMARKS[key]
    bounds = list(benchmark.fixed_bounds)
    best_value, best_x = math.inf, None
    for seed in range(restarts):
        result = differential_evolution(_safe(benchmark.function), bounds, popsize=40, maxiter=800, tol=0, atol=-1.0,
                                        mutation=(0.5, 1.0), recombination=0.8, polish=True, seed=seed)
        if result.fun < best_value:
            best_value, best_x = float(result.fun), [float(v) for v in result.x]
    return best_value, best_x


def write_reference_optima(restarts: int = 12, path: str = REFERENCE_OPTIMA_PATH) -> dict[str, float]:
    optima = {}
    for key in FUNCTIONS_WITHOUT_KNOWN_OPTIMUM:
        value, x = compute_reference_optimum(key, restarts)
        optima[key] = value
        print(f"{key}: f* = {value!r} at {np.array2string(np.asarray(x), precision=5)}")
    with open(path, "w") as f:
        json.dump(optima, f, indent=1)
    return optima
