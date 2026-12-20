import math
from typing import Dict, List, Tuple


class SaturationReset:
    """
    Switches the search to fine tuning when the minimal cost saturates, and back again when it does not help.

    In the normal phase, the count of consecutive generations without an improvement of the minimal cost is kept
    here (an improvement restarts it). When it reaches saturation_generations, the phase becomes narrowed:

    - the lower and the upper bound of every continuous decision variable are narrowed to the minimal and the
      maximal value of that variable in the surviving candidate solutions (the part kept by the elitism), widened
      by NARROWING_MARGIN times that span on each side (but never outside the original bounds), so the search
      continues in the region of the survivors, with some room around it;
    - the first-population benchmarks of the columnar diversity of the narrowed variables and of the cost
      diversity are cleared, so the diversity coefficients (and the standard deviation of the normal distribution
      mutations, which is calculated from them) are measured again, relative to the narrowed population.

    The narrowed phase lasts exactly saturation_generations generations, whether the minimal cost improves in it
    or not (an endless stream of tiny improvements would otherwise keep the search narrowed for most of the run).
    Then all the bounds and the benchmarks are restored to the values before the narrowing, and the cycle repeats.

    The step is never changed, and discrete decision variables (a step defining a value grid) are left alone.
    """

    # The narrowed range is never thinner than this fraction of the original range (survivors with identical values)
    MIN_RELATIVE_WIDTH = 1e-6
    # The narrowed range is widened by this multiple of the survivors' span on each side
    NARROWING_MARGIN = 2.0

    def __init__(self, saturation_generations: int, decision_variables) -> None:
        self.saturation_generations = saturation_generations
        self.decision_variables = decision_variables
        self.narrowed = False
        # generations without improvement in the normal phase, generations spent in the narrowed phase
        self._stagnation_generations = 0
        # decision variable -> (min_value, max_value, initial_st_dev) before the narrowing
        self._saved_decision_variables: Dict = {}
        self._saved_relative_cost_diversity_in_first_population = float("NaN")

    def update(self, population) -> bool:
        """
        Called after the costs are found and the population is updated.
        Returns:
            bool: True if the bounds changed, so the diversity coefficients must be calculated again
        """
        if not self.narrowed and population.generations_without_improvement == 0:
            self._stagnation_generations = 0
            return False
        self._stagnation_generations += 1
        if self._stagnation_generations < self.saturation_generations:
            return False
        self._stagnation_generations = 0
        if self.narrowed:
            self._restore(population)
            return True
        return self._narrow(population)

    def _narrow(self, population) -> bool:
        narrowed_any = False
        for decision_variable in self.decision_variables:
            if decision_variable.is_discrete:
                continue
            values = self._get_values(population, decision_variable)
            if not values:
                continue
            original = (decision_variable.min_value, decision_variable.max_value, decision_variable.initial_st_dev)
            new_min, new_max = self._get_narrowed_bounds(min(values), max(values), original[0], original[1])
            decision_variable.min_value = new_min
            decision_variable.max_value = new_max
            if decision_variable.is_discrete:
                # a very small step relative to the range counted as continuous. The narrowed range would turn it discrete.
                decision_variable.min_value = original[0]
                decision_variable.max_value = original[1]
                continue
            self._saved_decision_variables[decision_variable] = original
            # not set: it is captured from the survivors in the narrowed range at the next update
            decision_variable.initial_st_dev = -1.0
            narrowed_any = True
        if not narrowed_any:
            return False
        self._saved_relative_cost_diversity_in_first_population = population.relative_cost_diversity_in_first_population
        population.relative_cost_diversity_in_first_population = float("NaN")
        self.narrowed = True
        return True

    def _restore(self, population):
        for decision_variable, (min_value, max_value, initial_st_dev) in self._saved_decision_variables.items():
            decision_variable.min_value = min_value
            decision_variable.max_value = max_value
            decision_variable.initial_st_dev = initial_st_dev
        self._saved_decision_variables = {}
        population.relative_cost_diversity_in_first_population = self._saved_relative_cost_diversity_in_first_population
        self.narrowed = False

    def _get_narrowed_bounds(self, lowest: float, highest: float, min_value: float, max_value: float) -> Tuple[float, float]:
        span = max(highest - lowest, (max_value - min_value) * self.MIN_RELATIVE_WIDTH)
        margin = self.NARROWING_MARGIN * span
        return max(min_value, lowest - margin), min(max_value, highest + margin)

    @staticmethod
    def _get_values(population, decision_variable) -> List[float]:
        values = []
        for candidate_solution in population:
            for variable_value in candidate_solution:
                if variable_value.decision_variable == decision_variable and not math.isnan(variable_value.value):
                    values.append(variable_value.value)
        return values
