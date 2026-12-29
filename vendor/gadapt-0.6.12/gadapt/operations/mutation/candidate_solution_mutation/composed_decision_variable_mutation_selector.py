import random
from typing import List

from gadapt.operations.mutation.candidate_solution_mutation.base_decision_variable_mutation_rate_determinator import (
    BaseDecisionVariableMutationRateDeterminator,
)
from gadapt.operations.mutation.candidate_solution_mutation.base_decision_variable_mutation_selector import (
    BaseDecisionVariableMutationSelector,
)
from gadapt.operations.mutation.decision_variable_mutation.base_decision_variable_mutator import BaseDecisionVariableMutator


class ComposedDecisionVariableMutationSelector(BaseDecisionVariableMutationSelector):
    """
    Allows for the composition of multiple mutation selectors. The number of mutated decision variables
    is randomly split between them, and they are applied sequentially to the candidate solution.
    """

    def __init__(
        self,
        decision_variable_mutation_rate_determinator: BaseDecisionVariableMutationRateDeterminator,
        decision_variable_mutator: BaseDecisionVariableMutator,
    ) -> None:
        super().__init__(decision_variable_mutation_rate_determinator, decision_variable_mutator)
        self.selectors: List[BaseDecisionVariableMutationSelector] = []

    def append(self, selector: BaseDecisionVariableMutationSelector):
        """
        Appends mutation selectors to a list of selectors.
        Args:
            selector: An instance of the BaseDecisionVariableMutationSelector class that will be added to the list of selectors.
        """
        self.selectors.append(selector)

    def _mutate_candidate_solution(self):
        if self.candidate_solution is None:
            raise Exception("Candidate solution must not be null")
        if len(self.selectors) == 0:
            raise Exception("at least one selector must be added")
        if len(self.selectors) > 1:
            random.shuffle(self.selectors)
        remaining = self.number_of_mutation_decision_variables
        for i, s in enumerate(self.selectors):
            if remaining < 1:
                break
            is_last = i == len(self.selectors) - 1
            s.number_of_mutation_decision_variables = remaining if is_last else random.randint(1, remaining)
            s.candidate_solution = self.candidate_solution
            remaining -= s._mutate_candidate_solution()
        return self.number_of_mutation_decision_variables - remaining
