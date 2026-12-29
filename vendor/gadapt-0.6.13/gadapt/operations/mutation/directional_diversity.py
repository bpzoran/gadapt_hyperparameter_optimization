import math
import random
from typing import Optional

import numpy as np


class DirectionalDiversity:
    """
    Directional diversity: how far the kept candidate solutions are spread in every DIRECTION of the search space, and the
    operator that creates offspring from it.

    The other structural measures are taken along the axes: the variable columnar diversity is the spread of one decision
    variable, the parent structural diversity the mean difference of the single values, without the sign. Neither can tell
    that two decision variables change together. On a non-separable or rotated cost function that is what matters: the
    kept candidate solutions lie along a valley, which is long in one direction and narrow in the others, and both columns
    look equally diverse. This measure keeps the differences as vectors: the deviations of the kept candidate solutions
    from their mean. They contain the whole covariance of the population, in any coordinate system.

    An offspring is the centre of the population plus a random combination of all deviations, with normally distributed
    weights. So offspring are spread exactly as the kept candidate solutions are, far along the valley and little across it,
    and the steps get smaller by themselves as the diversity falls. The centre is a weighted mean of the better half, the
    best one counting most, so that it moves towards the better candidate solutions. The combination is multiplied by a scale, because the
    selection takes away diversity in every generation: with a scale of 1 the population converges too early. The scale is
    learned: it grows while more than TARGET_SUCCESS_RATE of these offspring are better than the median of the kept
    candidate solutions, and shrinks otherwise.

    The idea is not new. It is closest to AREX (Akimoto, Nagata, Sakuma, Ono & Kobayashi 2009), a multi-parent crossover with
    a weighted centre and an adaptive expansion rate. The parts come from:
    - multi-parent crossover which preserves the mean and the covariance of the population: UNDX (Ono & Kobayashi 1997), SPX
      (Tsutsui, Yamamura & Higuchi 1999), analysed by Kita, Ono & Kobayashi (1999);
    - the adaptation of the scale against premature convergence: Akimoto et al. (2009), and the adaptive variance scaling of
      Gaussian estimation of distribution algorithms, AMaLGaM (Bosman, Grahl & Thierens 2007);
    - the weighted recombination of the best candidate solutions, with the logarithmic weights of CMA-ES (Hansen &
      Ostermeier 2001);
    - the success rule for the step size (Rechenberg 1973), with the median as the reference, as in the median success rule
      (Ait Elhara, Auger & Hansen 2013).

    One instance is shared by all decision-variable mutation selectors of a run. start_run resets it. The vectors are relative to
    the ORIGINAL bounds (0 to 1), because saturation_to_reset changes the bounds during the run.
    """

    TARGET_SUCCESS_RATE = 0.2
    INITIAL_SCALE = 1.0
    MIN_SCALE = 0.3
    MAX_SCALE = 5.0
    # with fewer kept candidate solutions the usual mutation is used
    MIN_CANDIDATE_SOLUTIONS = 4

    def __init__(self, probability: float) -> None:
        self.probability = probability
        self._deviations: Optional[np.ndarray] = None

    def start_run(self, decision_variables):
        """
        Resets the state. Called before every run, while the decision variables have their original bounds.
        """
        self._decision_variables = decision_variables
        self._low = np.array([v.min_value for v in decision_variables], dtype=float)
        self._range = np.array([v.max_value for v in decision_variables], dtype=float) - self._low
        # a variable with a single possible value
        self._range[self._range <= 0.0] = 1.0
        self.scale = self.INITIAL_SCALE
        self._centre = None
        self._deviations = None
        self._median_cost = float("NaN")
        self._rng = np.random.default_rng(random.getrandbits(32))

    def update(self, population):
        """
        Measures the directional diversity of the kept candidate solutions. Called after the costs are found.
        """
        self._deviations = None
        if len(population) < self.MIN_CANDIDATE_SOLUTIONS:
            return
        values = np.array([[g.value for g in c] for c in population], dtype=float)
        positions = (values - self._low) / self._range
        number = len(positions)
        self._deviations = (positions - positions.mean(axis=0)) / math.sqrt(number)
        costs = np.array([c.cost_value for c in population], dtype=float)
        order = np.argsort(costs, kind="stable")
        self._median_cost = costs[order[number // 2]]
        # logarithmic weights by rank, 0 for the worse half
        weights = np.maximum(math.log(number / 2 + 0.5) - np.log(np.arange(1, number + 1)), 0.0)
        self._centre = (weights / weights.sum()) @ positions[order]

    def is_chosen_for(self, candidate_solution) -> bool:
        """
        Whether a candidate solution that is mutated gets its values from this operator
        """
        if candidate_solution.from_directional_diversity:
            # mutated again, to avoid a duplicate
            return True
        if candidate_solution.learned_step is not None:
            return False
        return random.random() < self.probability and self._deviations is not None

    def mutate(self, candidate_solution):
        """
        Replaces all values of the candidate solution
        """
        weights = self._rng.standard_normal(len(self._deviations))
        values = self._low + (self._centre + self.scale * (weights @ self._deviations)) * self._range
        central_values = self._low + self._centre * self._range
        for variable_value, value, central_value in zip(candidate_solution, values, central_values):
            decision_variable = variable_value.decision_variable
            low, high = decision_variable.min_value, decision_variable.max_value
            # A value outside the bounds is put halfway between the centre and the bound, not on it: many offspring
            # exactly on the bound would destroy the diversity of the variable.
            if value < low:
                value = (low + max(central_value, low)) / 2
            elif value > high:
                value = (high + min(central_value, high)) / 2
            variable_value.value = decision_variable.snap_to_grid(float(value))
            variable_value.adaptive_step = False
        candidate_solution.from_directional_diversity = True

    def learn(self, candidate_solution):
        """
        Learns the scale from the cost of a candidate solution that was created by this operator
        """
        if math.isnan(candidate_solution.cost_value) or math.isnan(self._median_cost):
            return
        success = candidate_solution.cost_value < self._median_cost
        change = (float(success) - self.TARGET_SUCCESS_RATE) / len(self._range)
        self.scale = min(max(self.scale * math.exp(change), self.MIN_SCALE), self.MAX_SCALE)
