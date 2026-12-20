import random

from gadapt.operations.mutation.candidate_solution_mutation.base_decision_variable_mutation_rate_determinator import (
    BaseDecisionVariableMutationRateDeterminator,
)
from gadapt.operations.mutation.candidate_solution_mutation.random_decision_variable_mutation_selector import (
    RandomDecisionVariableMutationSelector,
)
from gadapt.operations.sampling.base_sampling import BaseSampling
from gadapt.operations.mutation.decision_variable_mutation.base_decision_variable_mutator import BaseDecisionVariableMutator


class VariableColumnarDiversityDecisionVariableMutationSelector(RandomDecisionVariableMutationSelector):
    """
    Selects and mutates a candidate solution based on the variable columnar diversity of decision variables in the population.
    """

    def __init__(
        self,
        decision_variable_mutation_rate_determinator: BaseDecisionVariableMutationRateDeterminator,
        decision_variable_mutator: BaseDecisionVariableMutator,
        sampling: BaseSampling,
    ) -> None:
        super().__init__(decision_variable_mutation_rate_determinator, decision_variable_mutator)
        self._sampling = sampling

    def _mutate_candidate_solution(self):
        x_decision_variables = self._get_unmutated_variable_values()
        number_of_mutation_decision_variables = min(
            self.number_of_mutation_decision_variables, len(x_decision_variables)
        )
        if number_of_mutation_decision_variables < 1:
            # get_sample would return the whole list
            return 0
        # The sampling keeps the given order of equal coefficients. Many are equal (0 once the population has converged), and
        # without the shuffle the position of a decision variable would decide which of them are mutated.
        random.shuffle(x_decision_variables)
        decision_variables_for_mutation = self._sampling.get_sample(
            x_decision_variables,
            number_of_mutation_decision_variables,
            lambda g: g.decision_variable.columnar_diversity_coefficient,
        )
        for g in decision_variables_for_mutation:
            self._mutate_decision_variable(g)
        return len(decision_variables_for_mutation)
