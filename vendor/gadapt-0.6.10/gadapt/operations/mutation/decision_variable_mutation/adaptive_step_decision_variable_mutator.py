import math
import random
from typing import Optional

from gadapt.operations.mutation.decision_variable_mutation.base_decision_variable_mutator import BaseDecisionVariableMutator
from gadapt.operations.mutation.decision_variable_mutation.random_decision_variable_mutator import RandomDecisionVariableMutator


class AdaptiveStepDecisionVariableMutator(BaseDecisionVariableMutator):
    """
    Mutates a value by a normally distributed step whose width is learned for every decision variable from the outcome
    of the earlier steps (a success rule). When an offspring is better than the better of its parents, the width of each
    decision variable that got such a step grows by the factor SUCCESS_FACTOR, otherwise it shrinks by FAILURE_FACTOR.
    The width is stable where one step in five is successful.

    With the probability random_probability the new value is instead drawn anywhere in the range, which keeps the
    ability to leave a local optimum. These draws do not change the width.

    The width is a fraction of the range of the decision variable. It starts at max_step_width and never exceeds it.
    It is kept for the duration of one run.

    With min_success_rate set, the target success rate follows the relative cost diversity of the population: it is
    TARGET_SUCCESS_RATE (1/5) while the costs are as diverse as in the first population and falls linearly to
    min_success_rate as they converge. A lower target keeps wider steps, to make it harder to get stuck in one basin.
    SUCCESS_FACTOR stays fixed; the failure factor is set so that the width is stable at the target.
    """

    SUCCESS_LOG_FACTOR = 0.2
    SUCCESS_FACTOR = math.exp(SUCCESS_LOG_FACTOR)
    FAILURE_FACTOR = math.exp(-0.05)
    # the success rate where the width is stable with the fixed factors
    TARGET_SUCCESS_RATE = 0.2
    # the width of a continuous decision variable never gets below this
    ABSOLUTE_MIN_STEP_WIDTH = 1e-12

    def __init__(self, random_probability: float = 0.25, max_step_width: float = 0.6,
                 min_success_rate: Optional[float] = None, get_cost_diversity_function=None):
        self.random_probability = random_probability
        self.max_step_width = max_step_width if 0.0 < max_step_width <= 1.0 else 0.6
        self.min_success_rate = min_success_rate
        # returns the function that returns the relative cost diversity coefficient (set only when the run starts)
        self.get_cost_diversity_function = get_cost_diversity_function
        self._random_mutator = RandomDecisionVariableMutator()
        self._step_widths = {}

    def start_run(self):
        self._step_widths = {}

    def step_width(self, decision_variable) -> float:
        """
        The current width of the steps of a decision variable, as a fraction of its range
        """
        return self._step_widths.get(decision_variable.variable_id, self.max_step_width)

    def _make_mutated_value(self):
        if random.random() < self.random_probability:
            self._random_mutator.variable_value = self.variable_value
            return self._random_mutator._make_mutated_value()
        decision_variable = self.variable_value.decision_variable
        low, high = decision_variable.min_value, decision_variable.max_value
        current = self.variable_value.value
        if math.isnan(current):
            current = decision_variable.make_random_value()
        value = current + random.gauss(0.0, self.step_width(decision_variable)) * (high - low)
        # reflect at the bounds; the second min / max catches a step that is longer than the range
        if value < low:
            value = min(2 * low - value, high)
        if value > high:
            value = max(2 * high - value, low)
        if decision_variable.is_discrete:
            value = decision_variable.snap_to_grid(value)
            if value == current:
                # a step smaller than the grid: move by one step of the grid
                direction = random.choice([-1, 1])
                value = decision_variable.snap_to_grid(current + direction * decision_variable.step)
                if value == current:
                    value = decision_variable.snap_to_grid(current - direction * decision_variable.step)
        self.variable_value.adaptive_step = True
        return value

    def target_success_rate(self) -> float:
        """
        The success rate where the width is stable: TARGET_SUCCESS_RATE, or with min_success_rate set, between
        min_success_rate (converged costs) and TARGET_SUCCESS_RATE (costs as diverse as in the first population)
        """
        if self.min_success_rate is None or self.get_cost_diversity_function is None:
            return self.TARGET_SUCCESS_RATE
        coefficient_function = self.get_cost_diversity_function()
        coefficient = float("NaN") if coefficient_function is None else coefficient_function()
        if coefficient is None or math.isnan(coefficient):
            return self.TARGET_SUCCESS_RATE
        coefficient = max(0.0, min(1.0, coefficient))
        return self.min_success_rate + (self.TARGET_SUCCESS_RATE - self.min_success_rate) * coefficient

    def _failure_factor(self) -> float:
        if self.min_success_rate is None:
            return self.FAILURE_FACTOR
        # stable where p * SUCCESS_LOG_FACTOR = (1 - p) * failure log factor
        target = self.target_success_rate()
        return math.exp(-self.SUCCESS_LOG_FACTOR * target / (1.0 - target))

    def learn(self, candidate_solution):
        parent_cost = candidate_solution.parent_cost_value
        if math.isnan(parent_cost) or math.isnan(candidate_solution.cost_value):
            return
        if candidate_solution.cost_value < parent_cost:
            factor = self.SUCCESS_FACTOR
        else:
            factor = self._failure_factor()
        for variable_value in candidate_solution:
            if not variable_value.adaptive_step:
                continue
            decision_variable = variable_value.decision_variable
            min_step_width = self.ABSOLUTE_MIN_STEP_WIDTH
            if decision_variable.is_discrete:
                min_step_width = decision_variable.step / (decision_variable.max_value - decision_variable.min_value)
            width = max(self.step_width(decision_variable) * factor, min_step_width)
            self._step_widths[decision_variable.variable_id] = min(width, self.max_step_width)
