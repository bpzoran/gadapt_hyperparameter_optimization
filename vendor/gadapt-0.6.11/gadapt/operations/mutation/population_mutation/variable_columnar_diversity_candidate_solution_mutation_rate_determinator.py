import gadapt.utils.ga_utils as ga_utils
from gadapt.operations.mutation.population_mutation.base_candidate_solution_mutation_rate_determinator import (
    BaseCandidateSolutionMutationRateDeterminator,
)


class VariableColumnarDiversityCandidateSolutionMutationRateDeterminator(
    BaseCandidateSolutionMutationRateDeterminator
):
    """
    Determines the number of candidate solutions to be mutated in a population based on the variable-columnar-diversity coefficient of the decision variables.
    With use_recent_diversity, the diversity of each decision variable is relative to the one
    population_mutation_rate_diversity_lookback generations ago, instead of the first population.
    """

    def __init__(
        self,
        use_recent_diversity: bool = False,
    ) -> None:
        super().__init__()
        self.use_recent_diversity = use_recent_diversity

    def _get_mutation_rate(self) -> float:
        if self.use_recent_diversity:
            return 1.0 - ga_utils.average(
                [g.mutation_rate_columnar_diversity_coefficient for g in self.population.options.decision_variables]
            )
        return ga_utils.get_columnar_diversity_rate(self.population)

    def _get_number_of_mutation_candidate_solutions(self) -> int:
        mutation_rate = self._get_mutation_rate()
        f_return_value = mutation_rate * float(self.max_number_of_mutation_candidate_solutions)
        return round(f_return_value)
