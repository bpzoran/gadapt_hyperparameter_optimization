import random
from typing import Tuple

from gadapt.operations.crossover.base_crossover import BaseCrossover


class ArithmeticCrossover(BaseCrossover):
    """
    Whole arithmetic crossover. One random number alpha between 0 and 1 is drawn for a pair of parents and used for all
    decision variables, so both offspring lie on the straight line between the parents:
    alpha * father + (1 - alpha) * mother, and the other way round.

    The blending crossover draws one alpha for every decision variable, so its offspring lie anywhere in the box between the
    parents, which depends on the coordinate system. All decision variables are combined: with a crossover probability per
    decision variable the offspring would leave the line, so the crossover probability is not used.
    """

    _alpha = 0.5

    def _cross_genetic_material(self, crossover_prob: float):
        self._alpha = random.random()
        return super()._cross_genetic_material(1.0)

    def _combine(self) -> Tuple[float, float]:
        decision_variable = self._father_variable_value.decision_variable
        val_father = self._father_variable_value.value
        val_mother = self._mother_variable_value.value
        return (
            self._value(decision_variable, self._alpha * val_father + (1 - self._alpha) * val_mother),
            self._value(decision_variable, self._alpha * val_mother + (1 - self._alpha) * val_father),
        )

    @staticmethod
    def _value(decision_variable, value: float) -> float:
        # the rounding error of the combination can lead just outside the bounds
        value = min(max(value, decision_variable.min_value), decision_variable.max_value)
        return decision_variable.snap_to_grid(value)
