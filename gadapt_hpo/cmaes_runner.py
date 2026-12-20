"""
One CMA-ES run with an exact evaluation budget, as the gadapt_experiments project runs CMA-ES in the evaluation-budget modes
(research_experiments/runners/cmaes_experiment.py, _run_cmaes_with_budget): the `cmaes` library, a uniformly random initial mean
within the bounds, sigma = sigma_fraction x the mean range of the variables, and IPOP restarts (the population size is doubled and the
mean is a new random point) whenever CMA-ES converges, until the budget is used up. The best cost is kept across restarts.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from gadapt_hpo.errors import BudgetExceeded

# the two parameters that are optimized, and the current setting of the experiments (shared population size 64, sigma fraction 0.3)
CMAES_BASELINE: dict[str, Any] = dict(population_size=64, sigma_fraction=0.3)
CMAES_PARAMETER_NAMES = tuple(CMAES_BASELINE)


def cmaes_complete(config: dict[str, Any]) -> dict[str, Any]:
    unknown = set(config) - set(CMAES_PARAMETER_NAMES)
    if unknown:
        raise ValueError(f"unknown CMA-ES parameters: {', '.join(sorted(unknown))}")
    return {**CMAES_BASELINE, **config}


def run_cmaes(config: dict[str, Any], cost_function, bounds, budget: int, seed: int) -> float:
    """One CMA-ES run that makes exactly `budget` evaluations; returns the best cost found."""
    from cmaes import CMA  # imported here so that worker processes and tests import it only when they run CMA-ES

    c = cmaes_complete(config)
    lows = np.array([b[0] for b in bounds], dtype=float)
    highs = np.array([b[1] for b in bounds], dtype=float)
    cma_bounds = np.stack([lows, highs], axis=1)
    sigma = float(c["sigma_fraction"]) * float(np.mean(highs - lows))
    rng = np.random.default_rng(seed)

    evaluations = 0
    best = math.inf
    population_size = int(c["population_size"])
    while evaluations < budget:
        optimizer = CMA(mean=rng.uniform(lows, highs), sigma=sigma, bounds=cma_bounds, population_size=population_size,
                        seed=int(rng.integers(0, 2 ** 31 - 1)))
        while evaluations < budget:
            solutions = []
            for _ in range(optimizer.population_size):
                if evaluations >= budget:
                    break
                x = optimizer.ask()
                value = float(cost_function(x))
                evaluations += 1
                solutions.append((x, value))
                best = min(best, value)
            if len(solutions) < optimizer.population_size:
                break  # the budget is used up in the middle of a generation: it is not passed to tell()
            optimizer.tell(solutions)
            if optimizer.should_stop():
                break
        if evaluations < budget:
            population_size *= 2  # IPOP restart
    if evaluations != budget:
        raise BudgetExceeded(f"CMA-ES made {evaluations} evaluations, the budget is {budget}")
    return best
