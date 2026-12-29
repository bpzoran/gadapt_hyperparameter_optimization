import random
from math import isnan
from typing import List

from gadapt.adapters.ga_logging.logging_settings import gadapt_log_error
from gadapt.ga_model.candidate_solution import CandidateSolution
from gadapt.operations.mutation.population_mutation.base_candidate_solution_mutation_selector import (
    BaseCandidateSolutionMutationSelector,
)


class SameParentsCandidateSolutionMutationSelector(BaseCandidateSolutionMutationSelector):
    """
    Selects the candidate solutions whose parents are the same (see same_parents_tolerance) first, in random order.
    If there are fewer of them than candidate solutions to be mutated, the rest is selected randomly from the others.
    With must_mutate_for_same_parents all candidate solutions with the same parents are selected, even if there are more.
    """

    def _get_candidate_solutions_for_mutation(self) -> List[CandidateSolution]:
        if self.population is None:
            raise Exception("Population must not be null")
        if self.number_of_mutation_candidate_solutions == 0:
            return []
        candidate_solutions = self._get_unallocated_candidate_solutions(lambda _: random.random())
        if any(isnan(c.parent_structural_diversity_coefficient) for c in candidate_solutions):
            gadapt_log_error(f"{type(self).__name__}: parent diversity coefficient not set!")
        same_parents = [c for c in candidate_solutions if self._has_same_parents(c)]
        others = [c for c in candidate_solutions if not self._has_same_parents(c)]
        number = self.number_of_mutation_candidate_solutions
        if self.population.options.must_mutate_for_same_parents:
            number = max(number, len(same_parents))
        return (same_parents + others)[:number]
