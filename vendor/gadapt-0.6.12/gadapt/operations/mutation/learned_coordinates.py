import math
import random

import numpy as np


class LearnedCoordinates:
    """
    Crossover and mutation along learned directions instead of along the single decision variables.

    Every other operator changes one decision variable at a time, so it fails when a good move needs several of them
    together (non-separable and rotated cost functions). This one learns the covariance of the SUCCESSFUL steps, i.e. of
    the steps from the better parent to an offspring that is better than it. The principal axes of the covariance are the
    learned coordinates. An offspring gets, in these coordinates, most values from the better parent and the others from
    the other parent, and a few axes are mutated by a normally distributed step, longer along the axes where the
    successful steps were long. The overall step size is learned with a success rule.

    The idea is not new. It combines:
    - the covariance matrix adaptation of CMA-ES with its evolution path (Hansen & Ostermeier 2001: Completely Derandomized
      Self-Adaptation in Evolution Strategies), with the success-based update of the step size of the (1+1)-CMA-ES
      (Igel, Suttorp & Hansen 2006);
    - Adaptive Encoding (Hansen 2008: Adaptive Encoding: How to Render Search Coordinate System Invariant);
    - eigenvector-based crossover (Guo & Yang 2015: Enhancing Differential Evolution Utilizing Eigenvector-Based
      Crossover Operator).

    One instance is shared by all decision-variable mutation selectors of a run (the crossover has its own one), because
    they must use the same state. start_run resets it. The vectors are relative to the ORIGINAL bounds (0 to 1), because
    saturation_to_reset changes the bounds during the run.
    """

    INITIAL_STEP_SIZE = 0.3
    MAX_STEP_SIZE = 1.0
    # Far below the resolution of a double, so it does not limit the search. It only keeps the steps, which are divided by
    # the step size, and their squares finite after thousands of offspring in a row without success.
    MIN_STEP_SIZE = 1e-100
    # the success rate where the step size is stable
    TARGET_SUCCESS_RATE = 0.2
    # the probability that the value of an axis comes from the better parent
    BETTER_PARENT_PROBABILITY = 0.9
    # the expected number of mutated axes
    MUTATED_AXES = 3
    # the eigenvalues are at least this fraction of the largest one
    MIN_RELATIVE_EIGENVALUE = 1e-20

    def __init__(self, probability: float) -> None:
        self.probability = probability
        self._number_of_variables = 0

    def start_run(self, decision_variables):
        """
        Resets everything that was learned. Called before every run, while the decision variables have their original bounds.
        """
        self._decision_variables = decision_variables
        n = self._number_of_variables = len(decision_variables)
        self._low = np.array([v.min_value for v in decision_variables], dtype=float)
        self._range = np.array([v.max_value for v in decision_variables], dtype=float) - self._low
        # a variable with a single possible value: any other value is clipped to the bounds
        self._range[self._range <= 0.0] = 1.0
        self._path_rate = 2.0 / (n + 2)
        self._covariance_rate = 2.0 / (n * n + 6)
        self._damping = 1.0 + n / 2
        self.step_size = self.INITIAL_STEP_SIZE
        self._covariance = np.eye(n)
        self._path = np.zeros(n)
        # the axes are the columns of the matrix; the lengths have the geometric mean 1
        self._axes = np.eye(n)
        self._axis_lengths = np.ones(n)
        self._updates_since_decomposition = 0
        self._rng = np.random.default_rng(random.getrandbits(32))

    def is_chosen_for(self, candidate_solution) -> bool:
        """
        Whether a candidate solution that is mutated gets its values from this operator (instead of the usual result of the
        crossover and the mutation of the decision variables). One without stored parents, e.g. an immigrant, does not.
        """
        if candidate_solution.learned_step is not None:
            # Mutated again, to avoid a duplicate. The usual mutation would make the stored step wrong.
            return True
        return random.random() < self.probability and candidate_solution.parent_values is not None

    def mutate(self, candidate_solution):
        """
        Replaces all values of the candidate solution, and stores the step that led to them
        """
        self._decompose_covariance()
        n = self._number_of_variables
        better, other = ((values - self._low) / self._range for values in candidate_solution.parent_values)
        # crossover in the learned coordinates
        from_better = self._rng.random(n) < self.BETTER_PARENT_PROBABILITY
        base = np.where(from_better, better @ self._axes, other @ self._axes) @ self._axes.T
        # mutation of a few axes
        number_of_axes = max(1, self._rng.binomial(n, min(1, self.MUTATED_AXES / n)))
        mutated_axes = self._rng.choice(n, number_of_axes, replace=False)
        change = np.zeros(n)
        change[mutated_axes] = (
            self._axis_lengths[mutated_axes] * self._rng.standard_normal(number_of_axes) * math.sqrt(n / number_of_axes)
        )
        position = self._reflect(base + self.step_size * (change @ self._axes.T))
        values = self._low + position * self._range
        # the current bounds can be narrower than the original ones
        clipped_values = np.clip(
            values,
            [v.min_value for v in self._decision_variables],
            [v.max_value for v in self._decision_variables],
        )
        position = np.where(clipped_values == values, position, (clipped_values - self._low) / self._range)
        for variable_value, value in zip(candidate_solution, clipped_values):
            variable_value.value = float(value)
            variable_value.adaptive_step = False
        candidate_solution.learned_step = (position - better) / self.step_size

    def learn(self, candidate_solution):
        """
        Learns from the cost of a candidate solution that was created by this operator
        """
        parent_cost = candidate_solution.parent_cost_value
        if math.isnan(parent_cost) or math.isnan(candidate_solution.cost_value):
            return
        success = candidate_solution.cost_value < parent_cost
        change = (float(success) - self.TARGET_SUCCESS_RATE) / (1.0 - self.TARGET_SUCCESS_RATE) / self._damping
        self.step_size = max(min(self.step_size * math.exp(change), self.MAX_STEP_SIZE), self.MIN_STEP_SIZE)
        if not success:
            return
        self._path = (1.0 - self._path_rate) * self._path + math.sqrt(
            self._path_rate * (2.0 - self._path_rate)
        ) * candidate_solution.learned_step
        self._covariance = (1.0 - self._covariance_rate) * self._covariance + self._covariance_rate * np.outer(
            self._path, self._path
        )
        self._updates_since_decomposition += 1

    def _decompose_covariance(self):
        """
        Calculates the axes from the covariance. It is not done after every update, because it is the slowest part.
        """
        if self._updates_since_decomposition < max(1, self._number_of_variables // 4):
            return
        self._covariance = (self._covariance + self._covariance.T) / 2
        eigenvalues, self._axes = np.linalg.eigh(self._covariance)
        eigenvalues = np.maximum(
            eigenvalues, max(self.MIN_RELATIVE_EIGENVALUE * eigenvalues.max(), np.finfo(float).tiny)
        )
        self._axis_lengths = np.sqrt(eigenvalues / np.exp(np.mean(np.log(eigenvalues))))
        self._updates_since_decomposition = 0

    @staticmethod
    def _reflect(position):
        """
        Reflects the values outside 0 to 1 at the bounds; the clipping catches a step that is longer than the range
        """
        position = np.where(position < 0, -position, position)
        position = np.where(position > 1, 2 - position, position)
        return np.clip(position, 0, 1)
