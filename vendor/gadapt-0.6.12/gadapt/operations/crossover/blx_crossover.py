import random
from typing import Tuple

from gadapt.operations.crossover.base_crossover import BaseCrossover
from gadapt.operations.candidate_solution_update.base_candidate_solution_updater import (
    BaseCandidateSolutionUpdater,
)
from gadapt.operations.crossover.base_crossover_probability_determinator import BaseCrossoverProbabilityDeterminator
from gadapt.operations.mutation.candidate_solution_mutation.base_decision_variable_mutation_selector import BaseDecisionVariableMutationSelector


class BLXCrossover(BaseCrossover):
    """
    BLX-alpha (blend) crossover. Each of the two offspring values is drawn uniformly from the interval of the two
    parental values, extended by alpha times the distance between them on both sides, and clipped to the bounds
    of the decision variable (on the grid of the decision variable, for a variable with a step).

    Unlike the blending crossover (a convex combination of the parental values, which can never leave the interval of the
    parents), BLX can produce values outside it, so it does not shrink the diversity of the population in every generation.
    The two offspring values are drawn independently. With alpha = 0 the offspring values lie between the parental values.
    """

    def __init__(self, candidate_solution_updater: BaseCandidateSolutionUpdater, mutator: BaseDecisionVariableMutationSelector, crossover_rate_determinator: BaseCrossoverProbabilityDeterminator, alpha: float = 0.5):
        super(BLXCrossover, self).__init__(candidate_solution_updater, mutator, crossover_rate_determinator)
        self._alpha = alpha

    def _combine(self) -> Tuple[float, float]:
        decision_variable = self._father_variable_value.decision_variable
        val_father = self._father_variable_value.value
        val_mother = self._mother_variable_value.value
        low, high = min(val_father, val_mother), max(val_father, val_mother)
        extension = self._alpha * (high - low)
        low -= extension
        high += extension
        return self._draw(decision_variable, low, high), self._draw(decision_variable, low, high)

    @staticmethod
    def _draw(decision_variable, low: float, high: float) -> float:
        value = min(max(random.uniform(low, high), decision_variable.min_value), decision_variable.max_value)
        return decision_variable.snap_to_grid(value)
