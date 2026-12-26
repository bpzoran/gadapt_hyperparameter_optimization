"""Alternative parent-diversity and columnar-diversity measures for GAdapt, as patches of the vendored library (no change to its files).

Every GAdapt release vendored here (0.6.4 to 0.6.10) computes both measures with the same code, so the patches fit all of them:
- columnar diversity: `ColumnarDiversityDecisionVariableUpdater._update_decision_variables` sets `columnar_diversity_coefficient` of every
  decision variable after the costs are found: stdev of log(value - min + 1) over the population, divided by the same in the first
  population (`initial_st_dev`, re-captured after a saturation reset), clipped to [0, 1];
- parent structural diversity: `ParentDiversityCandidateSolutionUpdater` sets it on both offspring of a pair in the crossover: the mean over
  the decision variables of |mother - father| / (max - min), rounded to 8 decimals;
- parent cost diversity: |cost(father) - cost(mother)| / the absolute cost diversity of the first population, capped at 1.

`apply(name)` installs one variant (call it in every worker process, before the run). "current" installs nothing but the population
snapshot used by `trace.py`; the others change one measure and leave everything else as it is. Add a variant: write the function, add it to
VARIANTS with one line saying what it changes and why (the hypothesis), and run `compare.py`.
"""
import math
import statistics as stat

from gadapt.execution.ga_executor import GAExecutor
from gadapt.operations.candidate_solution_update.parent_diversity_candidate_solution_updater import (
    ParentDiversityCandidateSolutionUpdater,
)
from gadapt.operations.decision_variable_update.variable_columnar_diversity_decision_variable_updater import (
    ColumnarDiversityDecisionVariableUpdater,
)

LOOKBACK = 20  # generations, for columnar_lookback
# the sorted costs of the current population; the offspring of the last mutation step and how many of them were mutated; a callback
STATE = {"costs": [], "offspring": 0, "mutated": 0, "on_generation": None}
_ORIGINAL_FIND_COSTS = GAExecutor.find_costs
_ORIGINAL_MUTATE = GAExecutor.mutate
_APPLIED: list[str] = []


def _values_per_variable(population):
    out = {}
    for c in population:
        if c.is_immigrant:
            continue
        for g in c:
            out.setdefault(g.decision_variable, []).append(g.value)
    return out


def _mutate(self):
    """The executor's mutate, counting the offspring that could be chosen and how many were (before the costs remove some)."""
    population = self.population
    offspring = [c for c in population if math.isnan(c.cost_value) and not c.is_immigrant
                 and c.population_generation == population.population_generation]
    _ORIGINAL_MUTATE(self)
    STATE["offspring"], STATE["mutated"] = len(offspring), sum(1 for c in offspring if c.is_mutated)


def _find_costs(self):
    """The executor's find_costs, then a snapshot of the population that the variants and trace.py read."""
    _ORIGINAL_FIND_COSTS(self)
    population = self.population
    STATE["costs"] = sorted(c.cost_value for c in population if not math.isnan(c.cost_value))
    for dv, values in _values_per_variable(population).items():
        dv._m_spread = stat.pstdev(values) if len(values) > 1 else 0.0  # linear spread, in the variable's units
    if STATE["on_generation"] is not None:
        STATE["on_generation"](population)


# --- columnar diversity -------------------------------------------------------------------------------------------------------------

def _columnar(self, spread_of, reference_of):
    for g, values in _values_per_variable(self.population).items():
        if len(set(values)) <= 1:
            g.stacked, g.columnar_diversity_coefficient = True, 0.0
            continue
        g.stacked = False
        current = spread_of(g, values)
        if g.initial_st_dev < 0:  # the first population, or just after a saturation reset
            g.initial_st_dev = current
            g._m_history = []
        reference = reference_of(g, current)
        g.columnar_diversity_coefficient = 0.0 if reference == 0 else max(0.0, min(1.0, current / reference))


def _columnar_linear(self):
    # Hypothesis: the log of (value - min + 1) makes the measure depend on where in the range the population sits (a shifted optimum
    # changes it) and squeezes wide ranges; the plain stdev of the value relative to the range is position-free.
    _columnar(self, lambda g, values: stat.stdev(values) / (g.max_value - g.min_value), lambda g, current: g.initial_st_dev)


def _columnar_lookback(self):
    # Hypothesis: relative to the first population the coefficient is ~0 after ~10% of a run, so a rule driven by it acts as a constant;
    # relative to the widest spread of the last LOOKBACK generations it keeps telling a collapsing variable from a stable one.
    def reference(g, current):
        history = getattr(g, "_m_history", [])
        history.append(current)
        del history[:-LOOKBACK]
        g._m_history = history
        return max(history)
    _columnar(self, lambda g, values: stat.stdev([math.log(v - g.min_value + 1.0) for v in values]), reference)


# --- parent diversity ---------------------------------------------------------------------------------------------------------------

def _structural_relative_to_spread(self, mother_variable_value, father_variable_value):
    # Hypothesis: |mother - father| / range falls to ~1e-6 once the population converges, so the parents' ranking is noise; relative to
    # the population's current spread of that variable it stays on a 0..1 scale for the whole run. Not rounded (the rounding to 8
    # decimals turns most late values into exact ties and zeros).
    dv = father_variable_value.decision_variable
    spread = getattr(dv, "_m_spread", 0.0)
    difference = abs(mother_variable_value.value - father_variable_value.value)
    if spread <= 0:
        return 0.0 if difference == 0 else 1.0
    return min(1.0, difference / (2.0 * spread))


def _parent_cost_rank(self, father, mother):
    # Hypothesis: |cost difference| / the first population's cost spread is ~0 after a few generations (costs fall by many orders of
    # magnitude); the parents' distance in the current cost ranking is scale-free and keeps its meaning to the end.
    import bisect
    costs = STATE["costs"]
    if len(costs) < 2 or math.isnan(father.cost_value) or math.isnan(mother.cost_value):
        return float("NaN")
    rank = lambda x: bisect.bisect_left(costs, x)
    return abs(rank(father.cost_value) - rank(mother.cost_value)) / (len(costs) - 1)


VARIANTS = {
    "current": "the measures of the library, unchanged",
    "columnar_linear": "columnar diversity: stdev of the value / range, not of log(value - min + 1)",
    "columnar_lookback": (f"columnar diversity: relative to the widest spread of the last {LOOKBACK} generations, "
                          "not the first population"),
    "parent_structural_spread": ("parent structural diversity: |difference| / the population's spread of the variable, not / range; "
                                 "not rounded"),
    "parent_cost_rank": ("parent cost diversity: the parents' distance in the cost ranking, not |difference| / the first "
                         "population's spread"),
}


def apply(name: str) -> None:
    if name not in VARIANTS:
        raise SystemExit(f"unknown measure variant {name!r}; known: {', '.join(VARIANTS)}")
    if _APPLIED and _APPLIED[0] != name:
        raise RuntimeError(f"variant {_APPLIED[0]!r} is already applied in this process")
    if _APPLIED:
        return
    _APPLIED.append(name)
    GAExecutor.find_costs = _find_costs
    GAExecutor.mutate = _mutate
    if name == "columnar_linear":
        ColumnarDiversityDecisionVariableUpdater._update_decision_variables = _columnar_linear
    elif name == "columnar_lookback":
        ColumnarDiversityDecisionVariableUpdater._update_decision_variables = _columnar_lookback
    elif name == "parent_structural_spread":
        ParentDiversityCandidateSolutionUpdater._get_genetic_diversity = _structural_relative_to_spread
        ParentDiversityCandidateSolutionUpdater._get_parent_structural_diversity = (
            lambda self: sum(self._genetic_diversity) / len(self._genetic_diversity) if self._genetic_diversity else 0.0)
    elif name == "parent_cost_rank":
        ParentDiversityCandidateSolutionUpdater.calculate_parent_cost_diversity_coefficient = _parent_cost_rank
