import math
import statistics as stat
from typing import Dict, Optional

from gadapt.operations.decision_variable_update.base_decision_variable_updater import BaseDecisionVariableUpdater
from gadapt.utils.diversity_lookback import DiversityLookback


class ColumnarDiversityDecisionVariableUpdater(BaseDecisionVariableUpdater):
    """
    Calculates columnar diversity using Logarithmic Scaling to preserve
    sensitivity throughout the convergence curve.

    With mutation_rate_lookback set, it also updates the coefficient that sets the number of mutated candidate solutions:
    the same logarithmic standard deviation relative to the one `mutation_rate_lookback` generations ago.
    """

    def __init__(self, mutation_rate_lookback: Optional[int] = None):
        super().__init__()
        self.mutation_rate_lookback = mutation_rate_lookback
        self._mutation_rate_diversities: Dict[int, DiversityLookback] = {}

    def _update_mutation_rate_coefficient(self, decision_variable, log_stdev: float):
        if self.mutation_rate_lookback is None:
            return
        diversity_lookback = self._mutation_rate_diversities.setdefault(
            decision_variable.variable_id, DiversityLookback(self.mutation_rate_lookback)
        )
        coefficient = diversity_lookback.update(self.population.population_generation, log_stdev)
        # identical values have no diversity, also if they were identical that many generations ago
        decision_variable.mutation_rate_columnar_diversity_coefficient = coefficient if log_stdev > 0 else 0.0

    def _update_decision_variables(self):
        # 1. Group values by decision variable. The population holds the kept candidate solutions only. An immigrant that
        # was kept is one of them (and a parent like the others), so it counts, as in the cost diversity.
        values_per_variables = {}
        for c in self.population:
            for g in c:
                if g.decision_variable not in values_per_variables:
                    values_per_variables[g.decision_variable] = []
                values_per_variables[g.decision_variable].append(g.value)

        # 2. Process each decision variable
        for g, values in values_per_variables.items():
            # Check if population is identical for this decision variable
            if len(set(values)) <= 1:
                g.stacked = True
                g.columnar_diversity_coefficient = 0.0
                self._update_mutation_rate_coefficient(g, 0.0)
                continue

            g.stacked = False

            # 3. Logarithmic Transformation
            # Shift values by min_value and add 1.0 to ensure values are > 0 for log
            # This measures variety relative to the decision variable's search space range
            log_values = []
            for v in values:
                # Distance from min_value + 1.0 (to avoid log(0))
                shifted_v = (v - g.min_value) + 1.0
                log_values.append(math.log(shifted_v))

            # 4. Calculate Logarithmic Standard Deviation
            current_log_stdev = stat.stdev(log_values)
            self._update_mutation_rate_coefficient(g, current_log_stdev)

            # 5. Capture Benchmark (Initial Log Diversity)
            if g.initial_st_dev < 0:
                # initial_st_dev holds the initial logarithmic standard deviation (negative while not set)
                g.initial_st_dev = current_log_stdev

            # 6. Normalize to 0-1 range
            if g.initial_st_dev == 0:
                g.columnar_diversity_coefficient = 0.0
            else:
                # Ratio of current log-spread to initial log-spread
                normalized_div = current_log_stdev / g.initial_st_dev
                g.columnar_diversity_coefficient = max(0.0, min(1.0, normalized_div))