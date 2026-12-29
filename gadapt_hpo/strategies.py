"""
The optimization strategies whose hyperparameters can be optimized: GAdapt with diversity mutation (ten parameters), CMA-ES
(population size and sigma), SciPy Differential Evolution (popsize, strategy, mutation range, recombination) and PyGAD with random or with
adaptive mutation (population, elite, parents, selection, crossover, mutation probabilities). A strategy bundles its search space, its baseline (the current setting of the experiments project), the
check for configurations that cannot be run, and the function that makes one run with an exact evaluation budget.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Optional

from gadapt_hpo import search_space
from gadapt_hpo.cmaes_runner import CMAES_BASELINE, cmaes_complete, run_cmaes
from gadapt_hpo.pygad_runner import (CROSSOVERS, PARENT_SELECTIONS, PYGAD_ADAPTIVE_BASELINE, PYGAD_RANDOM_BASELINE, pygad_adaptive_complete,
                                     pygad_random_complete, run_pygad_adaptive, run_pygad_random)
from gadapt_hpo.scipy_de_runner import SCIPY_DE_BASELINE, SCIPY_DE_STRATEGIES, run_scipy_de, scipy_de_complete
from gadapt_hpo.search_space import Parameter

CMAES_PARAMETERS: tuple[Parameter, ...] = (
    Parameter("population_size", "int", 8, 512, log=True),
    Parameter("sigma_fraction", "float", 0.05, 0.6),
)

# popsize is a multiplier: the population is popsize x the number of variables. The mutation factor is dithered between the two values (the
# smaller one is the lower end of the range, see scipy_de_complete)
SCIPY_DE_PARAMETERS: tuple[Parameter, ...] = (
    Parameter("popsize", "int", 1, 20, log=True),
    Parameter("strategy", "categorical", choices=SCIPY_DE_STRATEGIES),
    Parameter("mutation_low", "float", 0.1, 1.5),
    Parameter("mutation_high", "float", 0.1, 1.5),
    Parameter("recombination", "float", 0.05, 1.0),
)

# PyGAD (the population, elite, parents, selection and crossover are common; the mutation differs). The probabilities are per gene: PyGAD
# replaces a mutated gene with a uniform random value within the bounds of the variable. The tournament size matters only for tournament
# selection, the blend alpha only for the blending crossover, the crossover probability only for the built-in crossovers.
_PYGAD_COMMON: tuple[Parameter, ...] = (
    Parameter("population_size", "int", 8, 256, log=True),
    Parameter("keep_elitism_percentage", "float", 5.0, 90.0),
    Parameter("parents_percentage", "float", 5.0, 100.0),
    Parameter("parent_selection", "categorical", choices=PARENT_SELECTIONS),
    Parameter("k_tournament", "int", 2, 10, active_if=lambda c: c["parent_selection"] == "tournament"),
    Parameter("crossover_type", "categorical", choices=CROSSOVERS),
    Parameter("blend_alpha", "float", 0.0, 1.0, active_if=lambda c: c["crossover_type"] == "blend"),
    Parameter("crossover_probability", "float", 0.1, 1.0, active_if=lambda c: c["crossover_type"] != "blend"),
)
_PYGAD_RANDOM_MUTATION = (Parameter("mutation_probability", "float", 0.002, 1.0, log=True),)
_PYGAD_ADAPTIVE_MUTATION = (Parameter("mutation_probability_low_quality", "float", 0.002, 1.0, log=True),
                            Parameter("mutation_probability_high_quality", "float", 0.002, 1.0, log=True))
PYGAD_RANDOM_PARAMETERS: tuple[Parameter, ...] = _PYGAD_COMMON + _PYGAD_RANDOM_MUTATION
PYGAD_ADAPTIVE_PARAMETERS: tuple[Parameter, ...] = _PYGAD_COMMON + _PYGAD_ADAPTIVE_MUTATION

# The "native" PyGAD space: only the crossovers of PyGAD itself (no blending crossover of the experiments, so no blend_alpha; every one of
# them uses the crossover probability). The parent selection may still be the roulette wheel of the experiments.
NATIVE_CROSSOVERS = tuple(c for c in CROSSOVERS if c != "blend")
_PYGAD_NATIVE_COMMON: tuple[Parameter, ...] = tuple(
    Parameter(p.name, p.kind, choices=NATIVE_CROSSOVERS) if p.name == "crossover_type" else
    Parameter(p.name, p.kind, p.low, p.high, log=p.log) if p.name == "crossover_probability" else p
    for p in _PYGAD_COMMON if p.name != "blend_alpha")
PYGAD_RANDOM_NATIVE_PARAMETERS: tuple[Parameter, ...] = _PYGAD_NATIVE_COMMON + _PYGAD_RANDOM_MUTATION
PYGAD_ADAPTIVE_NATIVE_PARAMETERS: tuple[Parameter, ...] = _PYGAD_NATIVE_COMMON + _PYGAD_ADAPTIVE_MUTATION
# the baseline of the native space: the common setting of the experiments with PyGAD's default crossover (single point, always applied)
NATIVE_BASELINE_CHANGES = dict(crossover_type="single_point", crossover_probability=1.0)


@dataclass(frozen=True)
class Strategy:
    name: str
    spaces: dict[str, tuple[Parameter, ...]]  # search space name -> parameters; "standard" is the default one
    baseline: dict[str, Any]
    complete: Callable[[dict[str, Any]], dict[str, Any]]
    infeasibility: Callable[[dict[str, Any]], Optional[str]]
    run: Callable[..., float]  # run(config, cost_function, bounds, budget, seed) -> best cost

    @property
    def parameter_names(self) -> tuple[str, ...]:
        return tuple(p.name for p in self.spaces["standard"])

    @property
    def all_parameter_names(self) -> set[str]:
        """The names of the parameters of all the search spaces of the strategy."""
        return {p.name for parameters in self.spaces.values() for p in parameters}

    def parameters(self, space: str = "standard") -> tuple[Parameter, ...]:
        return self.spaces[space]

    def baseline_for(self, space: str = "standard") -> dict[str, Any]:
        """The baseline configuration written with the parameters of the search space."""
        if space == "native":
            return {**self.baseline, **NATIVE_BASELINE_CHANGES}
        if space in search_space.DIVERSITY_SPACES:
            return search_space.diversity_baseline(space)
        if space in ("full4", "full5") or search_space.is_v6_space(space):
            if space == "as3":
                return search_space.BASELINE_AS3
            if space == "full7-pair":
                return search_space.BASELINE_PAIR
            if space == "full7-0611":
                return search_space.BASELINE_FULL7_0611
            if space == "full8-0613":
                return search_space.BASELINE_FULL8_0613
            if space == "full7-0612":
                return search_space.BASELINE_FULL7_0612
            if space == "full7":  # with the options of gadapt 0.6.7 off
                return {**search_space.BASELINE_V5, **search_space.V7_BASELINE_ONLY}
            if space == "full8":  # and with the ones of gadapt 0.6.9 and 0.6.10 off
                return {**search_space.BASELINE_V5, **search_space.V7_BASELINE_ONLY, **search_space.V8_BASELINE_ONLY}
            return search_space.BASELINE_V4 if space == "full4" else search_space.BASELINE_V5
        return search_space.BASELINE_FULL if search_space.is_full_space(space) else self.baseline

    def start_configuration(self, config: dict[str, Any], space: str = "standard") -> dict[str, Any]:
        """The configuration completed, and reduced to the parameters of the space that matter (what a study can enqueue as a trial)."""
        if space == "native":  # only the parameters of the space that matter
            c = self.complete(config)
            return {p.name: c[p.name] for p in self.spaces[space] if p.active_if is None or p.active_if(c)}
        if not search_space.is_full_space(space):
            return self.complete(config)
        if space in ("full7-0611", "full7-0612"):  # the number of mutation candidate solutions instead of the percentage of the other spaces
            config = search_space.to_full7_0611(config)
        completers = {"full4": search_space.complete_v4, "full5": search_space.complete_v5, "full6": search_space.complete_v5}
        c = (search_space.complete_v5 if search_space.is_v6_space(space) else completers.get(space, search_space.complete_full))(config)
        return {p.name: c[p.name] for p in search_space.active_parameters(c, space)}

    def suggest(self, trial, space: str = "standard") -> dict[str, Any]:
        """The configuration of an Optuna trial."""
        config: dict[str, Any] = {}
        for p in self.spaces[space]:
            if p.active_if is not None and not p.active_if(config):
                continue
            if p.kind == "int":
                config[p.name] = trial.suggest_int(p.name, int(p.low), int(p.high), log=p.log)
            elif p.kind == "float":
                config[p.name] = trial.suggest_float(p.name, p.low, p.high, log=p.log)
            else:
                config[p.name] = trial.suggest_categorical(p.name, list(p.choices))
        return config


def _run_gadapt(config, cost_function, bounds, budget, seed):
    from gadapt_hpo.evaluation import run_gadapt  # not at the top: evaluation.py imports this module

    return run_gadapt(config, cost_function, bounds, budget, seed)


STRATEGIES: dict[str, Strategy] = {
    "gadapt": Strategy("gadapt", search_space.SEARCH_SPACES, search_space.BASELINE, search_space.complete,
                       search_space.infeasibility, _run_gadapt),
    "cmaes": Strategy("cmaes", {"standard": CMAES_PARAMETERS}, CMAES_BASELINE, cmaes_complete, lambda config: None, run_cmaes),
    "scipy_de": Strategy("scipy_de", {"standard": SCIPY_DE_PARAMETERS}, SCIPY_DE_BASELINE, scipy_de_complete, lambda config: None,
                         run_scipy_de),
    "pygad_random": Strategy("pygad_random", {"standard": PYGAD_RANDOM_PARAMETERS, "native": PYGAD_RANDOM_NATIVE_PARAMETERS}, PYGAD_RANDOM_BASELINE, pygad_random_complete,
                             lambda config: None, run_pygad_random),
    "pygad_adaptive": Strategy("pygad_adaptive", {"standard": PYGAD_ADAPTIVE_PARAMETERS, "native": PYGAD_ADAPTIVE_NATIVE_PARAMETERS}, PYGAD_ADAPTIVE_BASELINE, pygad_adaptive_complete,
                               lambda config: None, run_pygad_adaptive),
}


def get_strategy(name: str) -> Strategy:
    if name not in STRATEGIES:
        raise ValueError(f"unknown strategy {name!r}; available: {', '.join(STRATEGIES)}")
    return STRATEGIES[name]
