"""
One PyGAD run with an evaluation budget, as the gadapt_experiments project runs PyGAD in the evaluation-budget modes
(research_experiments/runners/experiment.py, _create_pygad, and pygad_experiment.py, _install_budget_hooks): the genes are real numbers
whose space is {"low", "high"} (so a mutated gene is replaced by a uniform random value within its bounds), the fitness is the negated
cost, the elite (keep_elitism) is kept in the next generation, the crossover is the blending crossover of the experiments or a built-in one,
and the run is stopped from the on_generation callback when the next generation would exceed the budget.

Two strategies are optimized, which differ only in the mutation:
  pygad_random    mutation_type="random": every gene of an offspring is replaced with the probability mutation_probability
  pygad_adaptive  mutation_type="adaptive": the probability depends on the fitness of the offspring, mutation_probability_low_quality for
                  the ones that are worse than the average of the population and mutation_probability_high_quality for the others. PyGAD
                  evaluates the offspring before the mutation (to choose the probability) and again after it, so a generation costs twice
                  as many evaluations as with random mutation.

The experiments tie the number of parents to the elite (both are keep_elitism_percentage of the population); here they are two parameters
(keep_elitism_percentage and parents_percentage), with the baseline equal to the experiments: 64, 50 %, 50 %.
"""
from __future__ import annotations

import random
from typing import Any

import numpy as np

from gadapt_hpo.errors import BudgetExceeded
from gadapt_hpo.pygad_plugins import blend_crossover_pygad, get_pygad_parent_selection

PARENT_SELECTIONS = ("roulette_wheel", "sss", "rank", "tournament", "random")
CROSSOVERS = ("blend", "single_point", "two_points", "uniform", "scattered")

# the current setting of the experiments project: population 64, the best half is kept and is also the pool of parents, roulette wheel
# selection (ranks), blending crossover (alpha 0.5, no crossover probability), mutation probability 0.1 (random) or (0.6, 0.1) (adaptive)
PYGAD_COMMON_BASELINE: dict[str, Any] = dict(
    population_size=64,
    keep_elitism_percentage=50.0,
    parents_percentage=50.0,
    parent_selection="roulette_wheel",
    k_tournament=3,
    crossover_type="blend",
    blend_alpha=0.5,
    crossover_probability=1.0,
)
PYGAD_RANDOM_BASELINE: dict[str, Any] = {**PYGAD_COMMON_BASELINE, "mutation_probability": 0.1}
PYGAD_ADAPTIVE_BASELINE: dict[str, Any] = {**PYGAD_COMMON_BASELINE, "mutation_probability_low_quality": 0.6,
                                           "mutation_probability_high_quality": 0.1}


def pygad_counts(c: dict[str, Any]) -> tuple[int, int, int]:
    """(population, elite, parents) of a configuration: the number of solutions that are kept, and that mate, in a population."""
    population = int(c["population_size"])
    elite = min(max(1, round(float(c["keep_elitism_percentage"]) / 100 * population)), population - 1)
    parents = min(max(2, round(float(c["parents_percentage"]) / 100 * population)), population)
    return population, elite, parents


def pygad_complete(config: dict[str, Any], mutation: str) -> dict[str, Any]:
    """
    The configuration with the baseline values for the missing parameters. The parameters that do not matter in the configuration
    (the tournament size without tournament selection, the blend alpha without blending, the crossover probability of the blending
    crossover) get their baseline value, so that equal configurations are equal. The adaptive probabilities are put in descending order
    (low-quality solutions are mutated at least as often as the high-quality ones).
    """
    baseline = PYGAD_RANDOM_BASELINE if mutation == "random" else PYGAD_ADAPTIVE_BASELINE
    unknown = set(config) - set(baseline)
    if unknown:
        raise ValueError(f"unknown PyGAD parameters: {', '.join(sorted(unknown))}")
    c = {**baseline, **config}
    if c["parent_selection"] != "tournament":
        c["k_tournament"] = baseline["k_tournament"]
    if c["crossover_type"] != "blend":
        c["blend_alpha"] = baseline["blend_alpha"]
    else:
        c["crossover_probability"] = baseline["crossover_probability"]
    if mutation == "adaptive":
        high, low = sorted((float(c["mutation_probability_low_quality"]), float(c["mutation_probability_high_quality"])), reverse=True)
        c["mutation_probability_low_quality"], c["mutation_probability_high_quality"] = high, low
    return c


def run_pygad(config: dict[str, Any], cost_function, bounds, budget: int, seed: int, mutation: str) -> float:
    """One PyGAD run (random or adaptive mutation); returns the best cost found. It never makes more than `budget` evaluations."""
    import pygad  # imported here so that worker processes and tests import it only when they run PyGAD

    c = pygad_complete(config, mutation)
    population, elite, parents = pygad_counts(c)
    random.seed(seed)
    np.random.seed(seed)

    calls = [0]

    def fitness_func(ga_instance, solution, solution_idx):
        calls[0] += 1
        return 0 - float(cost_function(solution))

    if mutation == "random":
        mutation_probability = float(c["mutation_probability"])
    else:
        mutation_probability = [float(c["mutation_probability_low_quality"]), float(c["mutation_probability_high_quality"])]
    blend = c["crossover_type"] == "blend"
    ga = pygad.GA(num_generations=budget, num_parents_mating=parents,
                  parent_selection_type=get_pygad_parent_selection(c["parent_selection"]), K_tournament=int(c["k_tournament"]),
                  sol_per_pop=population, num_genes=len(bounds), gene_type=float,
                  gene_space=[{"low": low, "high": high} for low, high in bounds],
                  fitness_func=fitness_func, suppress_warnings=True, keep_elitism=elite,
                  crossover_type=blend_crossover_pygad if blend else c["crossover_type"],
                  crossover_probability=None if blend else float(c["crossover_probability"]),
                  mutation_type=mutation, mutation_probability=mutation_probability, stop_criteria=None)
    if blend:
        ga.blend_alpha = float(c["blend_alpha"])  # read by the blending crossover

    # stop before the next generation would exceed the budget; a generation costs as much as the most expensive one so far
    previous = [None]
    most_expensive = [0]

    def on_fitness(ga_instance, population_fitness):
        if previous[0] is None:  # the first call is the initial population
            previous[0] = calls[0]

    def on_generation(ga_instance):
        most_expensive[0] = max(most_expensive[0], calls[0] - previous[0])
        previous[0] = calls[0]
        return "stop" if calls[0] + most_expensive[0] > budget else None

    ga.on_fitness = on_fitness
    ga.on_generation = on_generation
    ga.run()
    if calls[0] > budget:
        raise BudgetExceeded(f"PyGAD made {calls[0]} evaluations, the budget is {budget}")
    return float(-max(ga.best_solutions_fitness))


def run_pygad_random(config, cost_function, bounds, budget, seed) -> float:
    return run_pygad(config, cost_function, bounds, budget, seed, "random")


def run_pygad_adaptive(config, cost_function, bounds, budget, seed) -> float:
    return run_pygad(config, cost_function, bounds, budget, seed, "adaptive")


def pygad_random_complete(config: dict[str, Any]) -> dict[str, Any]:
    return pygad_complete(config, "random")


def pygad_adaptive_complete(config: dict[str, Any]) -> dict[str, Any]:
    return pygad_complete(config, "adaptive")
