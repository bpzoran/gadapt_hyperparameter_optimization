import math
import sys
from typing import List, Optional

from gadapt.operations.population_update.base_population_updater import (
    BasePopulationUpdater,
)
from gadapt.utils import ga_utils
from gadapt.utils.diversity_lookback import DiversityLookback


class CostDiversityPopulationUpdater(BasePopulationUpdater):
    """
    Updates the cost diversity of the population: the absolute cost diversity and the relative
    cost diversity coefficient (1.0 for the first population, approaching 0.0 as the costs converge).

    With lookback set, it also updates the recent relative cost diversity coefficient: the same log-space
    diversity relative to the one `lookback` generations ago (or to the oldest one kept, early in a run),
    between 0.0 and 1.0. mutation_rate_lookback does the same for the coefficient that sets the number of mutated
    candidate solutions. The two are independent of each other.
    """

    def __init__(self, lookback: Optional[int] = None, mutation_rate_lookback: Optional[int] = None):
        super().__init__()
        self.lookback = lookback
        self.mutation_rate_lookback = mutation_rate_lookback
        self._recent_diversity = None if lookback is None else DiversityLookback(lookback)
        self._mutation_rate_diversity = (
            None if mutation_rate_lookback is None else DiversityLookback(mutation_rate_lookback)
        )

    def _get_costs(self) -> List[float]:
        """
        The costs that can be compared. Infinite costs (the usual way to mark a candidate solution as not allowed) and
        the highest float (the cost after an error in the cost function) say nothing about the spread of the costs. With
        one of them in the first population, every later diversity would be 0 relative to it, for the whole run.
        """
        return [
            c.cost_value
            for c in self.population.candidate_solutions
            if c.cost_value is not None and abs(c.cost_value) < sys.float_info.max
        ]

    def _calculate_absolute_cost_diversity(self):
        # NaN for fewer than two costs
        return ga_utils.average_difference(self._get_costs())

    def _log_cost_diversity(self) -> Optional[float]:
        """
        The average difference of the costs in log-space (None for fewer than two costs)
        """
        costs = self._get_costs()
        if len(costs) < 2:
            return None
        # Logarithms need values > 0. If the lowest cost is below 1, all values are shifted so that the lowest becomes 1.
        min_cost = min(costs)
        shift = 1.0 - min_cost if min_cost < 1.0 else 0.0
        return ga_utils.average_difference([math.log(v + shift) for v in costs])

    def _calculate_recent_coefficient(self, diversity_lookback: DiversityLookback) -> float:
        """
        The log-space diversity relative to the one lookback generations ago.
        1.0 = not lower than then, 0.0 = converged to identical costs since then.
        """
        current = self._log_cost_diversity()
        if current is None:
            return float("NaN")
        return diversity_lookback.update(self.population.population_generation, current)

    def calculate_coefficient_of_population_diversity(self) -> float:
        """
        Calculates diversity in log-space.
        1.0 = Same relative diversity as Generation 0.
        0.0 = Population has converged to identical costs.
        """
        current = self._log_cost_diversity()
        reference = self.population.relative_cost_diversity_in_first_population
        if reference is None or math.isnan(reference) or reference == 0:
            # There is no reference yet. A population without any spread of the costs cannot be one: all costs are equal
            # on a plateau, and every later diversity relative to 0 would count as converged. The first positive one is.
            if current is None:
                return 1.0 if len(self.population) > 1 else 0.0
            self.population.relative_cost_diversity_in_first_population = current
            return 1.0
        if current is None:
            return 0.0
        return max(0.0, min(1.0, current / reference))

    def _update_population(self):
        self.population.absolute_cost_diversity = (
            self._calculate_absolute_cost_diversity()
        )
        self.population.relative_cost_diversity_coefficient = (
            self.calculate_coefficient_of_population_diversity()
        )
        if self._recent_diversity is not None:
            self.population.recent_relative_cost_diversity_coefficient = (
                self._calculate_recent_coefficient(self._recent_diversity)
            )
        if self._mutation_rate_diversity is not None:
            self.population.mutation_rate_cost_diversity_coefficient = (
                self._calculate_recent_coefficient(self._mutation_rate_diversity)
            )
        if math.isnan(self.population.absolute_cost_diversity_in_first_population):
            self.population.absolute_cost_diversity_in_first_population = (
                self.population.absolute_cost_diversity
            )
