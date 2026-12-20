"""
One SciPy Differential Evolution run with an evaluation budget, as the gadapt_experiments project runs it in the evaluation-budget modes
(research_experiments/runners/scipy_de_experiment.py): scipy.optimize.differential_evolution with polish=False, no early stop
(tol = 0, atol < 0) and maxiter = budget // P - 1 generations, P being the population size (popsize x number of variables, at least 5), so
that (maxiter + 1) x P <= budget evaluations are made (a remainder smaller than P is left unused, as in the experiments).

The parameters that are optimized: popsize (the population is popsize x the number of variables), the DE strategy, the dither range of the
mutation factor F, and the recombination probability CR. The experiments project derives popsize from the common population size (64 // 50 = 1
at 50 variables); here it is a multiplier of the number of variables, so a configuration found for 50 variables is meant for 50 variables.
"""
from __future__ import annotations

from typing import Any

from gadapt_hpo.errors import BudgetExceeded

# the current setting of the experiments project at 50 variables: popsize 64 // 50 = 1, strategy best1exp, mutation (0.5, 1), CR 0.7
SCIPY_DE_BASELINE: dict[str, Any] = dict(popsize=1, strategy="best1exp", mutation_low=0.5, mutation_high=1.0, recombination=0.7)
SCIPY_DE_PARAMETER_NAMES = tuple(SCIPY_DE_BASELINE)

SCIPY_DE_STRATEGIES = ("best1bin", "best1exp", "rand1bin", "rand1exp", "rand2bin", "best2bin", "randtobest1bin", "currenttobest1bin")


def scipy_de_complete(config: dict[str, Any]) -> dict[str, Any]:
    """The configuration with the baseline values for the missing parameters; the two mutation values are put in ascending order."""
    unknown = set(config) - set(SCIPY_DE_PARAMETER_NAMES)
    if unknown:
        raise ValueError(f"unknown SciPy DE parameters: {', '.join(sorted(unknown))}")
    complete = {**SCIPY_DE_BASELINE, **config}
    low, high = sorted((float(complete["mutation_low"]), float(complete["mutation_high"])))
    complete["mutation_low"], complete["mutation_high"] = low, high
    return complete


def run_scipy_de(config: dict[str, Any], cost_function, bounds, budget: int, seed: int) -> float:
    """One DE run; returns the best cost found. It never makes more than `budget` evaluations."""
    from scipy.optimize import differential_evolution

    c = scipy_de_complete(config)
    number_of_variables = len(bounds)
    population = max(5, int(c["popsize"]) * number_of_variables)
    maxiter = budget // population - 1
    if maxiter < 1:
        raise ValueError(f"the evaluation budget {budget} is too small for SciPy DE with a population of {population}")

    evaluations = [0]

    def counted(x):
        evaluations[0] += 1
        return float(cost_function(x))

    result = differential_evolution(
        counted, bounds, strategy=c["strategy"], popsize=int(c["popsize"]), mutation=(c["mutation_low"], c["mutation_high"]),
        recombination=float(c["recombination"]), maxiter=maxiter, tol=0, atol=-1.0, polish=False, disp=False, rng=seed)
    if evaluations[0] != result.nfev or evaluations[0] != (maxiter + 1) * population or evaluations[0] > budget:
        raise BudgetExceeded(f"SciPy DE made {evaluations[0]} evaluations (nfev {result.nfev}), expected {(maxiter + 1) * population}, "
                             f"the budget is {budget}")
    return float(result.fun)
