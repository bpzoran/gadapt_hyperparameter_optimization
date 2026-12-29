import math
from typing import Optional

from gadapt.adapters.ga_logging.logging_settings import gadapt_log_error
from gadapt.operations.mutation.population_mutation.base_candidate_solution_mutation_rate_determinator import (
    BaseCandidateSolutionMutationRateDeterminator,
)


class CostDiversityCandidateSolutionMutationRateDeterminator(
    BaseCandidateSolutionMutationRateDeterminator
):
    """
    Determines the number of candidate solutions to be mutated in a population based on the cost diversity of the population.

    By default the mutation rate is 1 - the relative cost diversity coefficient, which comes close to 1 early in a run,
    as soon as the costs are much closer to each other than in the first population. With cost_decades set, the rate is
    the number of decades (powers of 10) by which the absolute cost diversity has fallen since the first population,
    divided by cost_decades, between 0 and 1. It rises steadily for as long as the population converges. It is then applied
    to at most the number of offspring: the upper bound comes from the population size and can be higher than that, and
    all offspring would be mutated long before the rate reaches 1.

    With use_recent_diversity, the rate is 1 - the cost diversity relative to the one population_mutation_rate_diversity_lookback
    generations ago, so it is high while the costs are converging and low while their diversity is steady.
    """

    def __init__(
        self,
        cost_decades: Optional[float] = None,
        use_recent_diversity: bool = False,
    ) -> None:
        super().__init__()
        self.cost_decades = cost_decades
        self.use_recent_diversity = use_recent_diversity

    def _get_mutation_rate(self) -> float:
        if (
            self.population.absolute_cost_diversity_in_first_population is None
            or math.isnan(self.population.absolute_cost_diversity_in_first_population)
            or self.population.absolute_cost_diversity is None
            or math.isnan(self.population.absolute_cost_diversity)
        ):
            gadapt_log_error("absolute_cost_diversity not set!")
            return 1.0
        if self.use_recent_diversity:
            coefficient = self.population.mutation_rate_cost_diversity_coefficient
            # NaN: fewer than two costs
            return 1.0 if math.isnan(coefficient) else 1.0 - coefficient
        if self.cost_decades is not None:
            reference = self.population.absolute_cost_diversity_in_first_population
            if 0.0 < reference < math.inf:
                return self._get_mutation_rate_by_decades(self.population.absolute_cost_diversity / reference)
            # equal or infinite costs in the first population: there is no reference to count the decades from
        return 1.0 - self.population.get_relative_cost_diversity_coefficient()

    def _get_mutation_rate_by_decades(self, relative_diversity: float) -> float:
        if relative_diversity <= 0.0:
            return 1.0
        return max(0.0, min(1.0, -math.log10(relative_diversity) / self.cost_decades))

    def _get_number_of_offspring(self) -> int:
        return sum(
            1
            for c in self.population
            if math.isnan(c.cost_value)
            and not c.is_immigrant
            and c.population_generation == self.population.population_generation
        )

    def _get_number_of_mutation_candidate_solutions(self) -> int:

        mutation_rate = self._get_mutation_rate()
        max_number = self.max_number_of_mutation_candidate_solutions
        if self.cost_decades is not None:
            max_number = min(max_number, self._get_number_of_offspring())
        f_return_value = mutation_rate * float(max_number)
        return round(f_return_value)
