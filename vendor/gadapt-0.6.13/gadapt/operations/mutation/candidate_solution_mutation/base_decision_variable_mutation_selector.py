from abc import ABC, abstractmethod

from gadapt.ga_model.variable_value import VariableValue
from gadapt.operations.mutation.candidate_solution_mutation.base_decision_variable_mutation_rate_determinator import (
    BaseDecisionVariableMutationRateDeterminator,
)
from gadapt.operations.mutation.decision_variable_mutation.base_decision_variable_mutator import BaseDecisionVariableMutator


class BaseDecisionVariableMutationSelector(ABC):
    """
    Provides a framework for selecting and mutating decision variables in a candidate solution.

    How many decision variables are mutated is decided by the rate determinator alone. A selector only
    decides which ones: _mutate_candidate_solution mutates number_of_mutation_decision_variables of the
    not yet mutated decision variables and returns how many it has mutated.
    """

    def __init__(
        self,
        decision_variable_mutation_rate_determinator: BaseDecisionVariableMutationRateDeterminator,
        decision_variable_mutator: BaseDecisionVariableMutator,
    ):
        """
        Args:
            decision_variable_mutation_rate_determinator: determines the number of decision variables to mutate
            decision_variable_mutator: mutates the value of a selected decision variable
        """
        self.candidate_solution = None
        self._decision_variable_mutation_rate_determinator = decision_variable_mutation_rate_determinator
        self._decision_variable_mutator = decision_variable_mutator
        self.number_of_mutation_decision_variables = -1
        self.focus = None  # a MutationFocus, if the late-stage mutation focus is on
        # the shared operators that create all values of a candidate solution, if their probability is set
        self.directional_diversity = None  # DirectionalDiversity
        self.learned_coordinates = None  # LearnedCoordinates

    def mutate(self, c, max_number_of_mutation_decision_variables: int):
        """
        Selects and mutates decision variables in the candidate solution
        Args:
            c: Candidate solution to mutate
            max_number_of_mutation_decision_variables: Upper bound of the number of mutated decision
                variables, passed to the rate determinator, which decides the number
        """
        self.candidate_solution = c
        for operator in (self.directional_diversity, self.learned_coordinates):
            if operator is not None and operator.is_chosen_for(c):
                self._before_mutated()
                operator.mutate(c)
                for g in c:
                    self._decision_variable_mutated(g)
                self._candidate_solution_mutated()
                return
        if self.focus is not None:
            self.focus.begin_candidate_solution()
        number_of_mutation_decision_variables = (
            self._decision_variable_mutation_rate_determinator.get_number_of_mutation_decision_variables(
                c, min(max_number_of_mutation_decision_variables, len(c))
            )
        )
        # at least one decision variable is mutated
        self.number_of_mutation_decision_variables = max(1, min(number_of_mutation_decision_variables, len(c)))
        self._before_mutated()
        self._mutate_candidate_solution()
        self._candidate_solution_mutated()

    def learn(self, candidate_solution):
        """
        Called for every offspring after its cost is found. Only a rate determinator that learns uses it.
        """
        self._decision_variable_mutation_rate_determinator.learn(candidate_solution)

    @abstractmethod
    def _mutate_candidate_solution(self) -> int:
        pass

    def _get_unmutated_variable_values(self):
        """
        Variable values of the candidate solution which are not mutated yet in the current mutation
        """
        mutated_ids = set(self.candidate_solution.mutated_variables_id_list)
        return [g for g in self.candidate_solution if g.decision_variable.variable_id not in mutated_ids]

    def _mutate_decision_variable(self, g: VariableValue):
        self._decision_variable_mutator.mutate(g)
        self._decision_variable_mutated(g)

    def _decision_variable_mutated(self, g):
        self.candidate_solution.mutated_variables_id_list.append(g.decision_variable.variable_id)
        self.candidate_solution.all_mutated_variable_ids.add(g.decision_variable.variable_id)

    def _candidate_solution_mutated(self):
        self.candidate_solution.is_mutated = True
        if self.candidate_solution.first_mutant_generation == 0:
            self.candidate_solution.first_mutant_generation += 1
        self.candidate_solution.last_mutant_generation = 1
        self.candidate_solution.set_candidate_solution_string_none()
        self.candidate_solution.reset_hash_cache()

    def _before_mutated(self):
        self.candidate_solution.mutated_variables_id_list.clear()
