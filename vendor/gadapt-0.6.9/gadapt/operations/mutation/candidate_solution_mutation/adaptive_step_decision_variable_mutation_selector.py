import random

from gadapt.operations.mutation.candidate_solution_mutation.base_decision_variable_mutation_rate_determinator import (
    BaseDecisionVariableMutationRateDeterminator,
)
from gadapt.operations.mutation.candidate_solution_mutation.random_decision_variable_mutation_selector import (
    RandomDecisionVariableMutationSelector,
)
from gadapt.operations.mutation.decision_variable_mutation.adaptive_step_decision_variable_mutator import (
    AdaptiveStepDecisionVariableMutator,
)
from gadapt.operations.mutation.decision_variable_mutation.base_decision_variable_mutator import BaseDecisionVariableMutator
from gadapt.operations.sampling.base_sampling import BaseSampling


class AdaptiveStepDecisionVariableMutationSelector(RandomDecisionVariableMutationSelector):
    """
    Selects the decision variables to mutate by the step width that the adaptive step mutator has learned for them.
    A wide step width means that the steps of that decision variable keep succeeding, so it is where the progress is,
    and such decision variables are preferred. A narrow width means that its steps keep failing.

    The sampling gives the lowest key the highest chance, so the key is the negative width. The widths of decision
    variables that have not been mutated yet are all equal (the maximal width), so the variable values are shuffled
    before sampling, or the position of a decision variable would decide.
    """

    def __init__(
        self,
        decision_variable_mutation_rate_determinator: BaseDecisionVariableMutationRateDeterminator,
        decision_variable_mutator: BaseDecisionVariableMutator,
        adaptive_step_mutator: AdaptiveStepDecisionVariableMutator,
        sampling: BaseSampling,
    ) -> None:
        super().__init__(decision_variable_mutation_rate_determinator, decision_variable_mutator)
        self._adaptive_step_mutator = adaptive_step_mutator
        self._sampling = sampling

    def _mutate_candidate_solution(self):
        x_decision_variables = self._get_unmutated_variable_values()
        number_of_mutation_decision_variables = min(
            self.number_of_mutation_decision_variables, len(x_decision_variables)
        )
        if number_of_mutation_decision_variables < 1:
            # get_sample would return the whole list
            return 0
        random.shuffle(x_decision_variables)
        decision_variables_for_mutation = self._sampling.get_sample(
            x_decision_variables,
            number_of_mutation_decision_variables,
            lambda g: -self._adaptive_step_mutator.step_width(g.decision_variable),
        )
        for g in decision_variables_for_mutation:
            self._mutate_decision_variable(g)
        return len(decision_variables_for_mutation)
