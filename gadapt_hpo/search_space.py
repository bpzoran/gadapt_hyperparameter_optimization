"""
The GAdapt configuration that is optimized: GAdapt with diversity mutation, as the gadapt_experiments project runs it
(research_experiments/runners/experiment.py), and the ten parameters that are tuned.

The other options of that configuration are fixed (FIXED_OPTIONS). Nothing but GAdapt with diversity mutation is optimized; none of
the other optimization techniques of the experiments project (SciPy DE, CMA-ES, PyGAD) exist in this project.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Optional

# the diversity-mutation configuration of the experiments project, with the ten tuned parameters at their current values. It is the
# first trial of every study, and the configuration the optimized ones are compared with.
BASELINE: dict[str, Any] = dict(
    population_size=64,
    keep_elitism_percentage=50.0,
    percentage_of_mutation_candidate_solutions=60.0,
    percentage_of_mutation_decision_variables=60.0,
    population_mutation="cost_diversity, variable_columnar_diversity, parent_diversity, random",
    candidate_solution_mutation="variable_columnar_diversity, random",
    decision_variable_mutation="variable_columnar_diversity,cost_diversity, random",
    crossover_probability=0.5,
    immigration_number=0,
    crossover="blending",
)

# options of that configuration that are not tuned
FIXED_OPTIONS: dict[str, Any] = dict(
    parent_selection="roulette_wheel",
    ensure_unique_individuals=False,
    mutation_focus_generations=None,
    logging=False,
)


@dataclass(frozen=True)
class Parameter:
    name: str
    kind: str  # "int", "float" or "categorical"
    low: Optional[float] = None
    high: Optional[float] = None
    log: bool = False
    choices: Optional[tuple] = None
    # a parameter that only matters in some configurations (e.g. the exploration probability of the mutation focus, which is used only
    # when the focus is on): it is suggested, and shown, only when active_if(the parameters suggested before it) is True
    active_if: Optional[Callable[[dict], bool]] = None

    def describe(self) -> str:
        if self.kind == "categorical":
            return " | ".join(f"'{c}'" for c in self.choices)
        return f"{self.kind} in [{self.low:g}, {self.high:g}]" + (" (log scale)" if self.log else "")


PARAMETERS: tuple[Parameter, ...] = (
    Parameter("population_size", "int", 16, 256, log=True),
    Parameter("keep_elitism_percentage", "float", 10.0, 80.0),
    Parameter("percentage_of_mutation_candidate_solutions", "float", 10.0, 100.0),
    Parameter("percentage_of_mutation_decision_variables", "float", 5.0, 100.0),
    Parameter("population_mutation", "categorical", choices=(
        "cost_diversity, variable_columnar_diversity, parent_diversity, random",
        "cost_diversity, variable_columnar_diversity, random",
        "variable_columnar_diversity, parent_diversity, random",
        "cost_diversity, parent_diversity, random",
        "cost_diversity, random",
    )),
    Parameter("candidate_solution_mutation", "categorical", choices=(
        "variable_columnar_diversity, random",
        "variable_columnar_diversity",
        "random",
    )),
    Parameter("decision_variable_mutation", "categorical", choices=(
        "variable_columnar_diversity,cost_diversity, random",
        "variable_columnar_diversity, random",
        "cost_diversity, random",
        "random",
    )),
    Parameter("crossover_probability", "float", 0.1, 1.0),
    Parameter("immigration_number", "int", 0, 8),
    Parameter("crossover", "categorical", choices=(
        "blending",
        "uniform",
        "blending, cost_diversity",
        "blending, variable_columnar_diversity, cost_diversity",
    )),
)

PARAMETER_NAMES = tuple(p.name for p in PARAMETERS)

# the "columnar" search space: the same ten parameters, with more ways to use variable_columnar_diversity (alone, or only with
# cost_diversity, without the random operator) in the population, decision variable and crossover choices. Meant for separable
# functions, where that operator helps (see the `compare` command).
_COLUMNAR_EXTRA_CHOICES = dict(
    population_mutation=("variable_columnar_diversity", "cost_diversity, variable_columnar_diversity"),
    decision_variable_mutation=("variable_columnar_diversity", "variable_columnar_diversity, cost_diversity",
                                "variable_columnar_diversity, cost_diversity, random"),
    crossover=("blending, variable_columnar_diversity", "uniform, variable_columnar_diversity, cost_diversity"),
)
PARAMETERS_COLUMNAR: tuple[Parameter, ...] = tuple(
    Parameter(p.name, p.kind, choices=p.choices + _COLUMNAR_EXTRA_CHOICES[p.name]) if p.name in _COLUMNAR_EXTRA_CHOICES else p
    for p in PARAMETERS)

# ---------------------------------------------------------------------------------------------------------------------------------------
# The "full" search space: every option of GAdapt with diversity mutation that can change the result of a run. The parameters that only
# switch the output on or off (logging, timeout, the exit criterion, the factory), the ones that are the same as another one
# (number_of_mutation_candidate_solutions and number_of_mutation_decision_variables, which the percentages replace), max_attempt_no
# (only for exit_check avg_cost / min_cost) and ensure_unique_individuals (continuous variables practically never repeat) are not tuned.
#
# The four option strings of GAdapt (population_mutation, candidate_solution_mutation, decision_variable_mutation, crossover) are lists of
# operators; each operator is a parameter that is on or off, so every combination can be tried (the earlier spaces offered a few of them).
# An empty list is not valid (the configuration is infeasible and gets the penalty score). The operator extreme_pointed is left out: it
# divides by the step of a variable and fails for continuous variables (without a step), which are the only ones of the benchmarks.
# ---------------------------------------------------------------------------------------------------------------------------------------
BOOLEAN = (False, True)
SAMPLINGS = ("roulette_wheel", "tournament", "from_top_to_bottom", "random")
GENERATIONS = (None, 1.0, 2.5, 5.0, 10.0, 25.0)

# the operators of every option string, in the order they are written to the string
OPERATORS: dict[str, tuple[tuple[str, str], ...]] = {
    "population_mutation": (("pm_cost_diversity", "cost_diversity"), ("pm_columnar", "variable_columnar_diversity"),
                            ("pm_parent_diversity", "parent_diversity"), ("pm_random", "random"), ("pm_strict", "strict")),
    "candidate_solution_mutation": (("cs_columnar", "variable_columnar_diversity"), ("cs_random", "random"), ("cs_strict", "strict")),
    "decision_variable_mutation": (("dv_columnar", "variable_columnar_diversity"), ("dv_cost_diversity", "cost_diversity"),
                                   ("dv_random", "random"), ("dv_normal_distribution", "normal_distribution")),
    "crossover": (("co_columnar", "variable_columnar_diversity"), ("co_cost_diversity", "cost_diversity"), ("co_fixed", "fixed")),
}
FLAG_TO_OPTION = {flag: option for option, operators in OPERATORS.items() for flag, _ in operators}


def _crossover_adapts(c: dict) -> bool:
    """The crossover probability follows the diversity of the population (between min and max) instead of being fixed."""
    return bool(c["co_cost_diversity"] or c["co_columnar"])


PARAMETERS_FULL: tuple[Parameter, ...] = (
    Parameter("population_size", "int", 8, 256, log=True),
    Parameter("keep_elitism_percentage", "float", 10.0, 90.0),
    # the mating pool is the elite candidate solutions (ratio 1), or this many times as many (at least 2, at most the population)
    Parameter("crossover_parents_ratio", "float", 0.25, 2.0, log=True),
    Parameter("immigration_number", "int", 0, 8),
    Parameter("parent_selection", "categorical", choices=SAMPLINGS),
    Parameter("percentage_of_mutation_candidate_solutions", "float", 10.0, 100.0),
    Parameter("percentage_of_mutation_decision_variables", "float", 2.0, 100.0, log=True),
    # population_mutation
    *(Parameter(flag, "categorical", choices=BOOLEAN) for flag, _ in OPERATORS["population_mutation"]),
    Parameter("parent_diversity_sampling", "categorical", choices=SAMPLINGS, active_if=lambda c: c["pm_parent_diversity"]),
    Parameter("must_mutate_for_same_parents", "categorical", choices=BOOLEAN, active_if=lambda c: c["pm_parent_diversity"]),
    # candidate_solution_mutation
    *(Parameter(flag, "categorical", choices=BOOLEAN) for flag, _ in OPERATORS["candidate_solution_mutation"]),
    Parameter("columnar_diversity_sampling", "categorical", choices=SAMPLINGS, active_if=lambda c: c["cs_columnar"]),
    # decision_variable_mutation
    *(Parameter(flag, "categorical", choices=BOOLEAN) for flag, _ in OPERATORS["decision_variable_mutation"]
      if flag != "dv_normal_distribution"),
    # the plain normal distribution is used only without the cost diversity one
    Parameter("dv_normal_distribution", "categorical", choices=BOOLEAN, active_if=lambda c: not c["dv_cost_diversity"]),
    # the lower and upper bound of the standard deviation of the diversity-based normal distribution mutations (relative to the range)
    Parameter("normal_distribution_mutation_min_std_dev", "float", 1e-6, 5e-2, log=True,
              active_if=lambda c: c["dv_columnar"] or c["dv_cost_diversity"]),
    Parameter("normal_distribution_mutation_max_std_dev", "float", 0.1, 1.5, log=True,
              active_if=lambda c: c["dv_columnar"] or c["dv_cost_diversity"]),
    Parameter("normal_distribution_mutation_min_std_dev_decay_generations", "categorical", choices=GENERATIONS,
              active_if=lambda c: c["dv_columnar"] or c["dv_cost_diversity"]),
    # mutation focus: with a number of generations, the mutation is narrowed while the minimal cost stagnates
    Parameter("mutation_focus_generations", "categorical", choices=GENERATIONS),
    Parameter("mutation_focus_exploration_probability", "float", 0.0, 1.0, active_if=lambda c: c["mutation_focus_generations"] is not None),
    # crossover: blending or uniform, and how the probability of crossover is determined
    Parameter("crossover_type", "categorical", choices=("blending", "uniform")),
    *(Parameter(flag, "categorical", choices=BOOLEAN) for flag, _ in OPERATORS["crossover"]),
    Parameter("crossover_probability", "float", 0.05, 1.0, active_if=lambda c: c["co_fixed"] or not _crossover_adapts(c)),
    # the range of an adaptive crossover probability: the smaller of the two values is the minimum
    Parameter("crossover_min_probability", "float", 0.05, 1.0, active_if=_crossover_adapts),
    Parameter("crossover_max_probability", "float", 0.05, 1.0, active_if=_crossover_adapts),
)

# the full configuration that is the same as the BASELINE above (and the defaults of GAdapt for the options it did not set)
_BASELINE_TOKENS = {option: {t.strip() for t in BASELINE[option].split(",")} for option in OPERATORS}
BASELINE_FULL: dict[str, Any] = dict(
    population_size=BASELINE["population_size"], keep_elitism_percentage=BASELINE["keep_elitism_percentage"],
    crossover_parents_ratio=1.0, immigration_number=BASELINE["immigration_number"], parent_selection="roulette_wheel",
    percentage_of_mutation_candidate_solutions=BASELINE["percentage_of_mutation_candidate_solutions"],
    percentage_of_mutation_decision_variables=BASELINE["percentage_of_mutation_decision_variables"],
    parent_diversity_sampling="roulette_wheel", must_mutate_for_same_parents=True, columnar_diversity_sampling="roulette_wheel",
    normal_distribution_mutation_min_std_dev=0.001, normal_distribution_mutation_max_std_dev=0.6,
    normal_distribution_mutation_min_std_dev_decay_generations=None, mutation_focus_generations=None,
    mutation_focus_exploration_probability=0.1,
    crossover_type="blending", crossover_blx_alpha=0.5, crossover_probability=BASELINE["crossover_probability"],
    crossover_min_probability=0.5, crossover_max_probability=1.0,
    saturation_reset_enabled=False, saturation_to_reset=None,
    **{flag: token in _BASELINE_TOKENS[option] for option, operators in OPERATORS.items() for flag, token in operators},
)

# The "full2" space: the full space for gadapt >= 0.5.7, which has the option saturation_to_reset, and with the ranges widened where the
# winners of the studies with the full space were at (or next to) the edge: the population size (the winners had 8, 9 and 11 with the
# range starting at 8; GAdapt accepts 4), the upper bound of the standard deviation (1.496 and 1.479 of a maximum of 1.5) and the
# percentage of the decision variables that are mutated (2.8% and 3.4% with the range starting at 2%).
# saturation_to_reset (a number of generations, or None = off): when the minimal cost does not improve in that many generations, the bounds
# of the continuous variables are narrowed around the surviving candidate solutions (and the diversities are measured again) for the
# same number of generations; then the original bounds are restored and the cycle repeats. A run of the benchmarks has up to tens of
# thousands of generations (a population with few new candidate solutions per generation), hence the wide range.
_WIDENED = {
    "population_size": Parameter("population_size", "int", 4, 256, log=True),
    "percentage_of_mutation_decision_variables": Parameter("percentage_of_mutation_decision_variables", "float", 1.0, 100.0, log=True),
    "normal_distribution_mutation_max_std_dev": Parameter(
        "normal_distribution_mutation_max_std_dev", "float", 0.1, 3.0, log=True,
        active_if=lambda c: c["dv_columnar"] or c["dv_cost_diversity"]),
}
PARAMETERS_FULL2: tuple[Parameter, ...] = (
    *(_WIDENED.get(p.name, p) for p in PARAMETERS_FULL),
    Parameter("saturation_reset_enabled", "categorical", choices=BOOLEAN),
    Parameter("saturation_to_reset", "int", 1, 5000, log=True, active_if=lambda c: c["saturation_reset_enabled"]),
)

# The "full3" space: full2 for gadapt >= 0.5.8, which has the crossover type "blx" (BLX-alpha: unlike "blending", it can produce values
# outside the interval of the parents) with the parameter crossover_blx_alpha, and with the share of mutated candidate solutions allowed
# to be much smaller (log scale from 2 %): with blx the search does not need the mutation as much to keep its diversity.
_FULL3 = {
    "crossover_type": Parameter("crossover_type", "categorical", choices=("blending", "uniform", "blx")),
    "percentage_of_mutation_candidate_solutions": Parameter("percentage_of_mutation_candidate_solutions", "float", 2.0, 100.0, log=True),
}
_BLX_ALPHA = Parameter("crossover_blx_alpha", "float", 0.0, 1.5, active_if=lambda c: c["crossover_type"] == "blx")


def _with_blx_alpha(parameters):
    for p in parameters:
        p = _FULL3.get(p.name, p)
        yield p
        if p.name == "crossover_type":
            yield _BLX_ALPHA


PARAMETERS_FULL3: tuple[Parameter, ...] = tuple(_with_blx_alpha(PARAMETERS_FULL2))

FULL_PARAMETER_NAMES = tuple(p.name for p in PARAMETERS_FULL3)

# ---------------------------------------------------------------------------------------------------------------------------------------
# The "full4" space, for gadapt >= 0.6.0: HOW MANY are mutated (the "rate" options) and WHICH ones (the "selection" options) are separate
# parameters, for the candidate solutions of the population and for the decision variables of a candidate solution:
#   population_mutation_rate             flags pmr_*   (how many candidate solutions)
#   population_mutation_selection        categorical   (which candidate solutions)
#   candidate_solution_mutation_rate     flags csr_*   (how many decision variables)
#   candidate_solution_mutation_selection categorical  (which decision variables)
# and the method of the crossover probability is the option crossover_probability_method (the flags co_*; none of them means fixed).
# The ranges of the other parameters are the ones of full3. The baseline of this space are the defaults of gadapt 0.6.0.
# ---------------------------------------------------------------------------------------------------------------------------------------
RATE_OPERATORS: dict[str, tuple[tuple[str, str], ...]] = {
    "population_mutation_rate": (("pmr_cost_diversity", "cost_diversity"), ("pmr_columnar", "variable_columnar_diversity"),
                                 ("pmr_random", "random"), ("pmr_strict", "strict")),
    "candidate_solution_mutation_rate": (("csr_columnar", "variable_columnar_diversity"), ("csr_random", "random"),
                                         ("csr_strict", "strict")),
}
SELECTION_CHOICES = dict(
    population_mutation_selection=("parent_diversity", "random", "parent_diversity, random"),
    candidate_solution_mutation_selection=("variable_columnar_diversity", "random", "variable_columnar_diversity, random"),
)


def _has(c: dict, option: str, token: str) -> bool:
    return token in {t.strip() for t in str(c[option]).split(",")}


def _v4_parameters():
    by_name = {p.name: p for p in PARAMETERS_FULL3}
    parent = lambda c: _has(c, "population_mutation_selection", "parent_diversity")
    columnar = lambda c: _has(c, "candidate_solution_mutation_selection", "variable_columnar_diversity")
    mutation = [
        *(Parameter(flag, "categorical", choices=BOOLEAN) for flag, _ in RATE_OPERATORS["population_mutation_rate"]),
        Parameter("population_mutation_selection", "categorical", choices=SELECTION_CHOICES["population_mutation_selection"]),
        Parameter("parent_diversity_sampling", "categorical", choices=SAMPLINGS, active_if=parent),
        Parameter("must_mutate_for_same_parents", "categorical", choices=BOOLEAN, active_if=parent),
        *(Parameter(flag, "categorical", choices=BOOLEAN) for flag, _ in RATE_OPERATORS["candidate_solution_mutation_rate"]),
        Parameter("candidate_solution_mutation_selection", "categorical",
                  choices=SELECTION_CHOICES["candidate_solution_mutation_selection"]),
        Parameter("columnar_diversity_sampling", "categorical", choices=SAMPLINGS, active_if=columnar),
    ]
    names = [p.name for p in PARAMETERS_FULL3]
    first, last = names.index("pm_cost_diversity"), names.index("columnar_diversity_sampling")
    return (*(by_name[n] for n in names[:first]), *mutation, *(by_name[n] for n in names[last + 1:]))


# parent_pool (a gadapt option that is not in the PyPI release yet): the parents are selected from the candidate solutions that were kept
# ("survivors", the default) or from all that were evaluated in the generation ("evaluated"). It is passed to GAdapt only when it is
# "evaluated", so that configurations that do not use it also run with a release without the option.
PARENT_POOLS = ("survivors", "evaluated")
PARAMETERS_FULL4: tuple[Parameter, ...] = (*_v4_parameters(), Parameter("parent_pool", "categorical", choices=PARENT_POOLS))
V4_PARAMETER_NAMES = tuple(p.name for p in PARAMETERS_FULL4)
_V4_ONLY_NAMES = frozenset(V4_PARAMETER_NAMES) - frozenset(FULL_PARAMETER_NAMES)

# the defaults of gadapt 0.6.0
BASELINE_V4: dict[str, Any] = {
    **{n: BASELINE_FULL[n] for n in V4_PARAMETER_NAMES if n in BASELINE_FULL},
    **dict(
        population_size=32, keep_elitism_percentage=50.0, percentage_of_mutation_candidate_solutions=50.0,
        percentage_of_mutation_decision_variables=20.0,
        pmr_cost_diversity=True, pmr_columnar=True, pmr_random=False, pmr_strict=False,
        population_mutation_selection="parent_diversity",
        csr_columnar=True, csr_random=True, csr_strict=False,
        candidate_solution_mutation_selection="variable_columnar_diversity, random",
        dv_columnar=True, dv_cost_diversity=False, dv_random=True, dv_normal_distribution=False,
        crossover_type="blending", co_columnar=False, co_cost_diversity=False, co_fixed=False, crossover_probability=0.5,
        parent_pool="survivors",
    ),
}


# ---------------------------------------------------------------------------------------------------------------------------------------
# The "full5" space, for gadapt >= 0.6.2: full4 and the "adaptive_step" mutation of the decision variables (flag dv_adaptive_step), with
# the share of its values that are drawn anywhere in the range (adaptive_step_random_probability). adaptive_step also uses
# normal_distribution_mutation_max_std_dev, as the largest width of its steps. A configuration of full4 is the same one in full5, with the
# flag off; the two options are passed to GAdapt only when the flag is on, so that the others also run with earlier releases.
# ---------------------------------------------------------------------------------------------------------------------------------------
V5_BASELINE_ONLY: dict[str, Any] = dict(dv_adaptive_step=False, adaptive_step_random_probability=0.25)
# the parameters of the full7 space (gadapt 0.6.7), off in every other space; see the full7 section below
V7_BASELINE_ONLY: dict[str, Any] = dict(as_diversity_target=False, adaptive_step_min_success_rate=0.05, csm_adaptive_step=False)
# the parameters of the as3 space (gadapt 0.6.8 and 0.6.9), off in every other space; see the as3 section below
AS3_BASELINE_ONLY: dict[str, Any] = dict(csr_adaptive_step=False, as_diversity_lookback=False, adaptive_step_diversity_lookback=50)
# the parameters of the full8 space (gadapt 0.6.10), off in every other space; see the full8 section below
V8_BASELINE_ONLY: dict[str, Any] = dict(learned_coordinates=False, learned_coordinates_probability=0.5, csr_adaptive_step=False)
# the parameters of the full7-0611 space (gadapt 0.6.11), off in every other space; see the full7-0611 section below. With
# number_of_mutation_candidate_solutions None, GAdapt uses percentage_of_mutation_candidate_solutions (every other space)
V11_BASELINE_ONLY: dict[str, Any] = dict(number_of_mutation_candidate_solutions=None, pmr_lookback=False,
                                         population_mutation_rate_diversity_lookback=20, pmr_cost_decades=False,
                                         population_mutation_rate_cost_decades=16.0)
# the parameter of the full7-0612 space (gadapt 0.6.12), at the GAdapt default in every other space; see the full7-0612 section below
V12_BASELINE_ONLY: dict[str, Any] = dict(same_parents_tolerance=5e-9)
# the parameter of the full8-0613 space (gadapt 0.6.13), off in every other space; see the full8-0613 section below
V13_BASELINE_ONLY: dict[str, Any] = dict(directional_diversity_probability=0.0)
DV_FLAGS_WITHOUT_ADAPTIVE_STEP = ("dv_columnar", "dv_cost_diversity", "dv_random", "dv_normal_distribution")


def _v5_parameters():
    out = []
    for p in PARAMETERS_FULL4:
        if p.name == "normal_distribution_mutation_min_std_dev":  # the flag has to be suggested before max_std_dev, which depends on it
            out.append(Parameter("dv_adaptive_step", "categorical", choices=BOOLEAN))
            out.append(Parameter("adaptive_step_random_probability", "float", 0.02, 0.8, log=True,
                                 active_if=lambda c: c["dv_adaptive_step"]))
        if p.name == "normal_distribution_mutation_max_std_dev":
            p = Parameter(p.name, p.kind, p.low, p.high, log=p.log,
                          active_if=lambda c: c["dv_columnar"] or c["dv_cost_diversity"] or c["dv_adaptive_step"])
        out.append(p)
    return tuple(out)


PARAMETERS_FULL5: tuple[Parameter, ...] = _v5_parameters()
BASELINE_V5: dict[str, Any] = {**BASELINE_V4, **V5_BASELINE_ONLY}


def complete_v5(config: dict[str, Any]) -> dict[str, Any]:
    return {**V5_BASELINE_ONLY, **V7_BASELINE_ONLY, **AS3_BASELINE_ONLY, **V8_BASELINE_ONLY, **V11_BASELINE_ONLY, **V12_BASELINE_ONLY, **V13_BASELINE_ONLY, **complete_v4(config)}


def is_v4(config: dict[str, Any]) -> bool:
    """Whether the configuration uses the separate rate and selection parameters of the full4 and full5 spaces."""
    return any(name in _V4_ONLY_NAMES or name in V5_BASELINE_ONLY or name in V7_BASELINE_ONLY or name in AS3_BASELINE_ONLY
               or name in V8_BASELINE_ONLY or name in V11_BASELINE_ONLY or name in V12_BASELINE_ONLY or name in V13_BASELINE_ONLY
               for name in config)


def complete_v4(config: dict[str, Any]) -> dict[str, Any]:
    unknown = set(config) - set(V4_PARAMETER_NAMES) - set(V5_BASELINE_ONLY) - set(V7_BASELINE_ONLY) - set(AS3_BASELINE_ONLY) - set(V8_BASELINE_ONLY) - set(V11_BASELINE_ONLY) - set(V12_BASELINE_ONLY) - set(V13_BASELINE_ONLY)
    if unknown:
        raise ValueError(f"unknown parameters: {', '.join(sorted(unknown))}")
    c = {**BASELINE_V4, **config}
    if config.get("dv_adaptive_step"):
        # the full6 space does not suggest the other mutators of the decision variables with adaptive_step (it is used on its own):
        # the ones it leaves out are off, not at the baseline (full5 always sets them, so its configurations do not change)
        c.update({flag: False for flag in DV_FLAGS_WITHOUT_ADAPTIVE_STEP if flag not in config})
    c["crossover_min_probability"], c["crossover_max_probability"] = sorted(
        (float(c["crossover_min_probability"]), float(c["crossover_max_probability"])))
    return c


def _v4_options(c: dict[str, Any]) -> dict[str, Any]:
    # the options that are the same as in the full space are made by _full_options (with the old mutation flags all off); the operator
    # strings of the mutation of the full space are then replaced by the rate and selection options
    old_flags = {flag: False for option in ("population_mutation", "candidate_solution_mutation") for flag, _ in OPERATORS[option]}
    options = _full_options({**c, **old_flags})
    del options["population_mutation"], options["candidate_solution_mutation"]
    for option, operators in RATE_OPERATORS.items():
        options[option] = ", ".join(token for flag, token in operators if c[flag])
    for option in SELECTION_CHOICES:
        options[option] = c[option]
    options["crossover"] = c["crossover_type"]
    options["crossover_probability_method"] = ", ".join(token for flag, token in OPERATORS["crossover"] if c[flag]) or "fixed"
    if c["parent_pool"] != "survivors":
        options["parent_pool"] = c["parent_pool"]
    if c.get("csr_adaptive_step"):  # gadapt 0.6.9; it does not need the adaptive_step mutation of the decision variables
        rate = options["candidate_solution_mutation_rate"]
        options["candidate_solution_mutation_rate"] = ", ".join(filter(None, (rate, "adaptive_step")))
    if c.get("dv_adaptive_step"):
        options["decision_variable_mutation"] = ", ".join(filter(None, (options["decision_variable_mutation"], "adaptive_step")))
        options["adaptive_step_random_probability"] = float(c.get("adaptive_step_random_probability",
                                                                  V5_BASELINE_ONLY["adaptive_step_random_probability"]))
        # the options of gadapt 0.6.7 (full7), passed only when they are on, so that the other configurations run with earlier releases
        if c.get("as_diversity_target"):
            options["adaptive_step_min_success_rate"] = float(c["adaptive_step_min_success_rate"])
            if c.get("as_diversity_lookback"):  # gadapt 0.6.8
                options["adaptive_step_diversity_lookback"] = int(c["adaptive_step_diversity_lookback"])
        if c.get("csm_adaptive_step"):
            options["candidate_solution_mutation_selection"] = f"{options['candidate_solution_mutation_selection']}, adaptive_step"
    # the option of gadapt 0.6.10 (full8), passed only when it is on (csr_adaptive_step, of 0.6.9, is above)
    if c.get("learned_coordinates"):
        options["learned_coordinates_probability"] = float(c.get("learned_coordinates_probability",
                                                                 V8_BASELINE_ONLY["learned_coordinates_probability"]))
    # the options of gadapt 0.6.11 (full7-0611), passed only when they are used, so that the other configurations run with earlier releases
    if c.get("number_of_mutation_candidate_solutions") is not None:  # it replaces the percentage
        options["number_of_mutation_candidate_solutions"] = int(c["number_of_mutation_candidate_solutions"])
        del options["percentage_of_mutation_candidate_solutions"]
    if _rate_lookback_on(c):
        options["population_mutation_rate_diversity_lookback"] = int(c["population_mutation_rate_diversity_lookback"])
    elif c.get("pmr_cost_decades") and c.get("pmr_cost_diversity"):
        options["population_mutation_rate_cost_decades"] = float(c["population_mutation_rate_cost_decades"])
    # the option of gadapt 0.6.12 (full7-0612), passed only when it is not the default, so that the other configurations run with earlier releases
    if float(c.get("same_parents_tolerance", 5e-9)) != V12_BASELINE_ONLY["same_parents_tolerance"]:
        options["same_parents_tolerance"] = float(c["same_parents_tolerance"])
    # the option of gadapt 0.6.13 (full8-0613), passed only when it is on
    if float(c.get("directional_diversity_probability", 0.0)) > 0:
        options["directional_diversity_probability"] = float(c["directional_diversity_probability"])
    return options


def _rate_lookback_on(c: dict[str, Any]) -> bool:
    """Whether population_mutation_rate_diversity_lookback (gadapt 0.6.11) applies: it needs a diversity rule in the rate."""
    return bool(c.get("pmr_lookback") and (c.get("pmr_cost_diversity") or c.get("pmr_columnar")))


def _v4_infeasibility(c: dict[str, Any]) -> Optional[str]:
    for option, operators in RATE_OPERATORS.items():
        if not any(c[flag] for flag, _ in operators) and not (option == "candidate_solution_mutation_rate" and c.get("csr_adaptive_step")):
            return f"infeasible: no operator is chosen for {option}"
    if not any(c.get(flag) for flag in ("dv_columnar", "dv_cost_diversity", "dv_random", "dv_normal_distribution", "dv_adaptive_step")):
        return "infeasible: no operator is chosen for decision_variable_mutation"
    # GAdapt rejects a tournament sampling of the decision variables when their rate and selection are both only the columnar diversity
    # (and no number_of_mutation_decision_variables is set, which these spaces never do)
    if (c["csr_columnar"] and not c["csr_random"] and not c["csr_strict"] and not c.get("csr_adaptive_step")
            and c["candidate_solution_mutation_selection"] == "variable_columnar_diversity"
            and c["columnar_diversity_sampling"] == "tournament"):
        return "infeasible: tournament sampling with only the columnar diversity as rate and selection of the decision variables"
    return None


# ---------------------------------------------------------------------------------------------------------------------------------------
# The "full6" space: full5 with at least one diversity mutation, the rules of the GAdapt README, and no parameter that cannot change the
# run.
# - At least one diversity mutation rule (diversity_violation; a trial without one gets the penalty score and is not run):
#   population_mutation_rate with cost_diversity or variable_columnar_diversity, population_mutation_selection with parent_diversity,
#   candidate_solution_mutation_rate or candidate_solution_mutation_selection with variable_columnar_diversity, or
#   decision_variable_mutation with variable_columnar_diversity, cost_diversity or adaptive_step (adaptive_step_random_probability is
#   always above 0 here).
# - adaptive_step is used on its own (README: "meant to be used on its own, because it already includes the random values"): with it, the
#   other mutators of the decision variables are not suggested and are off.
# - percentage_of_mutation_decision_variables is suggested only when candidate_solution_mutation_rate has random or strict (README: the
#   variable_columnar_diversity rate "does not depend on number_of_mutation_decision_variables").
# - The samplings of the parent diversity and of the columnar diversity selection do not offer "random": the selection would then not
#   depend on the diversity (README), which is the "random" selection, a choice of its own.
# - "fixed" among the methods of the crossover probability (co_fixed) only together with an adaptive method: alone it is the default.
# - As in full5: normal_distribution only without cost_diversity (GAdapt ignores it then), the lower bound of the standard deviation and
#   its decay only with variable_columnar_diversity or cost_diversity, the upper bound also with adaptive_step, the samplings and
#   must_mutate_for_same_parents only with the diversity selections, crossover_blx_alpha only with blx, crossover_probability only with the
#   fixed method, its min and max only with an adaptive one, the exploration probability only with the mutation focus, saturation_to_reset
#   only when it is enabled.
# ---------------------------------------------------------------------------------------------------------------------------------------
DIVERSITY_SAMPLINGS = tuple(s for s in SAMPLINGS if s != "random")


def _uses_std_dev_bounds(c: dict) -> bool:
    return bool(c.get("dv_columnar") or c.get("dv_cost_diversity"))


def _v6_parameters():
    from dataclasses import replace

    by_name = {p.name: p for p in PARAMETERS_FULL5}
    parent = lambda c: _has(c, "population_mutation_selection", "parent_diversity")
    columnar = lambda c: _has(c, "candidate_solution_mutation_selection", "variable_columnar_diversity")
    not_adaptive = lambda c: not c["dv_adaptive_step"]
    head = ("population_size", "keep_elitism_percentage", "crossover_parents_ratio", "immigration_number", "parent_selection",
            "percentage_of_mutation_candidate_solutions")
    mutation = (
        *(by_name[flag] for flag, _ in RATE_OPERATORS["population_mutation_rate"]),
        by_name["population_mutation_selection"],
        replace(by_name["parent_diversity_sampling"], choices=DIVERSITY_SAMPLINGS, active_if=parent),
        replace(by_name["must_mutate_for_same_parents"], active_if=parent),
        *(by_name[flag] for flag, _ in RATE_OPERATORS["candidate_solution_mutation_rate"]),
        by_name["candidate_solution_mutation_selection"],
        replace(by_name["columnar_diversity_sampling"], choices=DIVERSITY_SAMPLINGS, active_if=columnar),
        replace(by_name["percentage_of_mutation_decision_variables"], active_if=lambda c: c["csr_random"] or c["csr_strict"]),
        by_name["dv_adaptive_step"],
        by_name["adaptive_step_random_probability"],
        replace(by_name["dv_columnar"], active_if=not_adaptive),
        replace(by_name["dv_cost_diversity"], active_if=not_adaptive),
        replace(by_name["dv_random"], active_if=not_adaptive),
        replace(by_name["dv_normal_distribution"], active_if=lambda c: not c["dv_adaptive_step"] and not c["dv_cost_diversity"]),
        replace(by_name["normal_distribution_mutation_min_std_dev"], active_if=_uses_std_dev_bounds),
        replace(by_name["normal_distribution_mutation_max_std_dev"], active_if=lambda c: _uses_std_dev_bounds(c) or c["dv_adaptive_step"]),
        replace(by_name["normal_distribution_mutation_min_std_dev_decay_generations"], active_if=_uses_std_dev_bounds),
    )
    names = [p.name for p in PARAMETERS_FULL5]
    tail = names[names.index("mutation_focus_generations"):]
    # "fixed" among the methods of the crossover probability matters only together with an adaptive one (alone it is the default)
    changed = {"co_fixed": replace(by_name["co_fixed"], active_if=_crossover_adapts),
               "crossover_probability": replace(by_name["crossover_probability"],
                                                active_if=lambda c: c.get("co_fixed") or not _crossover_adapts(c))}
    return (*(by_name[n] for n in head), *mutation, *(changed.get(n, by_name[n]) for n in tail))


PARAMETERS_FULL6: tuple[Parameter, ...] = _v6_parameters()


def diversity_violation(config: dict[str, Any]) -> Optional[str]:
    """Why the configuration of the full6 space uses no diversity mutation rule, or None.

    Note: adaptive_step is counted here, although its step size is learned from the success of the offspring, not from the diversity
    (GAdapt README). The rule is kept as it is so that the full6 studies stay comparable; none of their trials relies on adaptive_step as
    its only "diversity" rule (checked 18.12.2026). The diversity spaces below treat adaptive_step as a non-diversity operator."""
    c = complete_v5(config)
    if (c["pmr_cost_diversity"] or c["pmr_columnar"] or c["csr_columnar"]
            or _has(c, "population_mutation_selection", "parent_diversity")
            or _has(c, "population_mutation_selection", "same_parents")  # gadapt 0.6.12: it uses the parent structural diversity
            or _has(c, "candidate_solution_mutation_selection", "variable_columnar_diversity")
            or c["dv_columnar"] or c["dv_cost_diversity"]
            or float(c["directional_diversity_probability"]) > 0  # gadapt 0.6.13
            or (c["dv_adaptive_step"] and float(c["adaptive_step_random_probability"]) > 0)):
        return None
    return "rejected: the configuration uses no diversity mutation rule"


# ---------------------------------------------------------------------------------------------------------------------------------------
# The diversity spaces: full6 with the diversity rules fixed, to measure what each rule contributes. Every other parameter is tuned as in
# full6, so a study of one of these spaces finds the best GAdapt configuration that uses exactly the given diversity rules.
# - div-none: no diversity rule (the control): the rates and selections are random or strict, the decision variables are mutated with
#   random and normal_distribution values.
# - div-only-<rule>: only that diversity mutation rule (the non-diversity operators of the same option are still tuned, e.g. random next
#   to cost_diversity in population_mutation_rate).
# - div-all: every diversity mutation rule at once (adaptive_step is then off: it is meant to be used on its own).
# The crossover probability is fixed in all of them (its diversity methods co_columnar and co_cost_diversity are off), so that only the
# diversity of the mutation differs. adaptive_step (a step size learned from the success of the offspring, not from the diversity) is off,
# except in the spaces with the suffix "+as", where it is a tuned alternative of the non-diversity mutation of the decision variables.
# ---------------------------------------------------------------------------------------------------------------------------------------
DIVERSITY_OFF: dict[str, tuple] = dict(
    pmr_cost_diversity=(False,), pmr_columnar=(False,), population_mutation_selection=("random",),
    csr_columnar=(False,), candidate_solution_mutation_selection=("random",),
    dv_columnar=(False,), dv_cost_diversity=(False,), co_columnar=(False,), co_cost_diversity=(False,),
)
DIVERSITY_RULES: dict[str, dict[str, tuple]] = dict(
    pmr_cost=dict(pmr_cost_diversity=(True,)),
    pmr_columnar=dict(pmr_columnar=(True,)),
    parent_selection=dict(population_mutation_selection=("parent_diversity", "parent_diversity, random")),
    csr_columnar=dict(csr_columnar=(True,)),
    columnar_selection=dict(candidate_solution_mutation_selection=("variable_columnar_diversity", "variable_columnar_diversity, random")),
    dv_columnar=dict(dv_columnar=(True,), dv_adaptive_step=(False,)),
    dv_cost=dict(dv_cost_diversity=(True,), dv_adaptive_step=(False,)),
)


def _restricted(fixed: dict[str, tuple]) -> tuple[Parameter, ...]:
    """The full6 parameters, each one named in `fixed` turned into a categorical one with the given choices."""
    out = []
    for p in PARAMETERS_FULL6:
        if p.name in fixed:
            p = Parameter(p.name, "categorical", choices=tuple(fixed[p.name]), active_if=p.active_if)
        out.append(p)
    return tuple(out)


def _diversity_spaces() -> dict[str, tuple[Parameter, ...]]:
    spaces = {}
    for adaptive_step, suffix in ((False, ""), (True, "+as")):
        base = {**DIVERSITY_OFF, **({} if adaptive_step else dict(dv_adaptive_step=(False,)))}
        spaces["div-none" + suffix] = _restricted(base)
        for rule, on in DIVERSITY_RULES.items():
            spaces[f"div-only-{rule}" + suffix] = _restricted({**base, **on})
    every = {k: v for rule in DIVERSITY_RULES.values() for k, v in rule.items()}
    spaces["div-all"] = _restricted({**DIVERSITY_OFF, **every})
    return spaces


DIVERSITY_SPACES = _diversity_spaces()


def diversity_baseline(space: str) -> dict[str, Any]:
    """The baseline of full6 (the defaults of gadapt 0.6.0) with the fixed parameters of the diversity space at their first choice, and
    random added to the population mutation rate when no diversity is left in it (GAdapt needs an operator there)."""
    c = dict(BASELINE_V5)
    for p in DIVERSITY_SPACES[space]:
        if p.kind == "categorical" and c.get(p.name) not in p.choices:
            c[p.name] = p.choices[0]
    if not any(c[flag] for flag, _ in RATE_OPERATORS["population_mutation_rate"]):
        c["pmr_random"] = True
    return c


# ---------------------------------------------------------------------------------------------------------------------------------------
# The "full7" space, for gadapt >= 0.6.7: full6 and the two new options of the "adaptive_step" mutation, both suggested only when
# dv_adaptive_step is on (they need it):
# - as_diversity_target + adaptive_step_min_success_rate (0.01-0.2, log): the target success rate of adaptive_step follows the relative
#   cost diversity of the population, 0.2 at full diversity down to the given value when converged (off: the fixed 1/5 target);
# - csm_adaptive_step: "adaptive_step" added to candidate_solution_mutation_selection (the decision variables with the widest learned
#   step width are preferred; README: combine it with "random", which the selection categorical offers).
# The rule of at least one diversity mutation is the one of full6. A configuration of full6 is the same one in full7, with both off.
# ---------------------------------------------------------------------------------------------------------------------------------------
def _v7_parameters():
    adaptive = lambda c: bool(c.get("dv_adaptive_step"))
    new = (Parameter("as_diversity_target", "categorical", choices=BOOLEAN, active_if=adaptive),
           Parameter("adaptive_step_min_success_rate", "float", 0.01, 0.2, log=True,
                     active_if=lambda c: adaptive(c) and bool(c.get("as_diversity_target"))),
           Parameter("csm_adaptive_step", "categorical", choices=BOOLEAN, active_if=adaptive))
    names = [p.name for p in PARAMETERS_FULL6]
    at = names.index("adaptive_step_random_probability") + 1
    return (*PARAMETERS_FULL6[:at], *new, *PARAMETERS_FULL6[at:])


PARAMETERS_FULL7: tuple[Parameter, ...] = _v7_parameters()


# ---------------------------------------------------------------------------------------------------------------------------------------
# The "full8" space, for gadapt >= 0.6.10: full7 and the options that gadapt 0.6.9 and 0.6.10 added:
# - learned_coordinates + learned_coordinates_probability (0.05-1): the probability that a mutated candidate solution gets its values from
#   the crossover and mutation along the learned principal axes of the successful steps (0.6.10);
# - crossover_type "arithmetic": one random number per pair of parents (0.6.10). It does not use the crossover probability, so the
#   parameters of the probability are not suggested with it;
# - csr_adaptive_step: "adaptive_step" in candidate_solution_mutation_rate, the number of mutated decision variables that was successful
#   before (0.6.9). It does not need the adaptive_step mutation, and its upper limit is percentage_of_mutation_decision_variables.
# adaptive_step_diversity_lookback (0.6.8) is left out: it only changes the diversity target of adaptive_step, which lost in every group of the
# 0.6.7 retune. In the gadapt_0610 study (rotated) the 12 best trials do use that target, so the lookback is an open question there.
# None of them is a diversity rule: the rule of at least one diversity mutation is the one of full6. A configuration of full7 is the same
# one in full8, with all of them off.
# ---------------------------------------------------------------------------------------------------------------------------------------
def _v8_parameters():
    from dataclasses import replace

    uses_probability = lambda c: c["crossover_type"] != "arithmetic"
    adapts = lambda c: bool(c.get("co_cost_diversity") or c.get("co_columnar"))
    changed = {
        "percentage_of_mutation_decision_variables": lambda c: c["csr_random"] or c["csr_strict"] or c["csr_adaptive_step"],
        "co_columnar": uses_probability,
        "co_cost_diversity": uses_probability,
        "co_fixed": lambda c: uses_probability(c) and adapts(c),
        "crossover_probability": lambda c: uses_probability(c) and bool(c.get("co_fixed") or not adapts(c)),
        "crossover_min_probability": lambda c: uses_probability(c) and adapts(c),
        "crossover_max_probability": lambda c: uses_probability(c) and adapts(c),
    }
    out = []
    for p in PARAMETERS_FULL7:
        if p.name in changed:
            p = replace(p, active_if=changed[p.name])
        if p.name == "crossover_type":
            p = replace(p, choices=(*p.choices, "arithmetic"))
        if p.name == "population_size":
            out.append(Parameter("learned_coordinates", "categorical", choices=BOOLEAN))
            out.append(Parameter("learned_coordinates_probability", "float", 0.05, 1.0, active_if=lambda c: c["learned_coordinates"]))
        out.append(p)
        if p.name == "csr_strict":
            out.append(Parameter("csr_adaptive_step", "categorical", choices=BOOLEAN))
    return tuple(out)


PARAMETERS_FULL8: tuple[Parameter, ...] = _v8_parameters()


# ---------------------------------------------------------------------------------------------------------------------------------------
# The "dvdiv-pd" space (the user's rules of 21.12.2026, separable functions): full6 without adaptive_step, and with three diversity rules
# that every configuration must use (dvdiv_pd_violation; a trial without them gets the penalty score and is not run):
# - decision_variable_mutation: variable_columnar_diversity or cost_diversity, or both (random and normal_distribution optional);
# - population_mutation_selection: parent_diversity, alone or with random;
# - population_mutation_rate: cost_diversity or variable_columnar_diversity, or both (random and strict optional).
# Every other parameter (the candidate solution rate and selection, the crossover and its probability methods, ...) is tuned as in full6.
# ---------------------------------------------------------------------------------------------------------------------------------------
PARAMETERS_DVDIV_PD: tuple[Parameter, ...] = _restricted(dict(
    dv_adaptive_step=(False,), population_mutation_selection=("parent_diversity", "parent_diversity, random")))


def dvdiv_pd_violation(config: dict[str, Any]) -> Optional[str]:
    """Why the configuration breaks a rule of the dvdiv-pd space, or None."""
    c = complete_v5(config)
    if c["dv_adaptive_step"]:
        return "rejected: adaptive_step is not allowed"
    if not (c["dv_columnar"] or c["dv_cost_diversity"]):
        return "rejected: decision_variable_mutation needs variable_columnar_diversity or cost_diversity"
    if not _has(c, "population_mutation_selection", "parent_diversity"):
        return "rejected: population_mutation_selection needs parent_diversity"
    if not (c["pmr_cost_diversity"] or c["pmr_columnar"]):
        return "rejected: population_mutation_rate needs cost_diversity or variable_columnar_diversity"
    return None


# ---------------------------------------------------------------------------------------------------------------------------------------
# The "full7-pair" space (the user's request of 26.12.2026, non-separable functions): full7 with adaptive_step and cost_diversity both
# required in decision_variable_mutation, the other mutators of the decision variables off. GAdapt then picks one of the two at random
# for every mutated variable (its composed mutator). full6 and full7 use adaptive_step on its own (README); a plain screen of the pair in
# the tuned winners (analysis/combine/run_combine.py) did not combine their strengths, so the rest of the configuration is tuned around
# it here. cost_diversity counts as the diversity rule, so no other one is required. The lower bound of the standard deviation and its
# decay are suggested (cost_diversity uses them; adaptive_step ignores the lower bound), as are the full7 options of adaptive_step.
# ---------------------------------------------------------------------------------------------------------------------------------------
PAIR_FIXED = dict(dv_adaptive_step=(True,), dv_cost_diversity=(True,), dv_columnar=(False,), dv_random=(False,),
                  dv_normal_distribution=(False,))


def _pair_parameters():
    out = []
    for p in PARAMETERS_FULL7:
        if p.name in PAIR_FIXED:
            p = Parameter(p.name, "categorical", choices=PAIR_FIXED[p.name])  # always suggested (full6 makes some depend on the others)
        out.append(p)
    return tuple(out)


PARAMETERS_FULL7_PAIR: tuple[Parameter, ...] = _pair_parameters()
# the baseline of the space (its first trial): the one of full7, with the pair in the mutation of the decision variables
BASELINE_PAIR: dict[str, Any] = {**BASELINE_V5, **V7_BASELINE_ONLY, **{k: v[0] for k, v in PAIR_FIXED.items()}}


def pair_violation(config: dict[str, Any]) -> Optional[str]:
    """Why the configuration breaks a rule of the full7-pair space (not exactly adaptive_step and cost_diversity), or None."""
    c = complete_v5(config)
    if not (c["dv_adaptive_step"] and c["dv_cost_diversity"]):
        return "rejected: decision_variable_mutation needs both adaptive_step and cost_diversity"
    if any(c[flag] for flag in ("dv_columnar", "dv_random", "dv_normal_distribution")):
        return "rejected: decision_variable_mutation has only adaptive_step and cost_diversity"
    return None


# ---------------------------------------------------------------------------------------------------------------------------------------
# The "full7-0611" space, for gadapt >= 0.6.11 (the user's request of 27.12.2026; full7, not full8, by the user's choice): full7 with
# - number_of_mutation_candidate_solutions (int 1-128, log) instead of percentage_of_mutation_candidate_solutions: the upper bound of the
#   number of mutated candidate solutions. GAdapt requires it to be at most the kept candidate solutions minus immigration_number, except
#   with the lookback below (it then mutates at most all offspring); a trial above that limit gets the penalty score and is not run.
#   A configuration of another space is converted by mutation_candidates_from_percentage, the number GAdapt makes of its percentage;
# - pmr_lookback + population_mutation_rate_diversity_lookback (int 1-100, log), only with cost_diversity or variable_columnar_diversity
#   in population_mutation_rate: the diversity that sets the number of mutated candidate solutions is compared with the one this many
#   generations ago instead of the first population;
# - pmr_cost_decades + population_mutation_rate_cost_decades (2-64, log), only with cost_diversity in the rate and without the lookback
#   (GAdapt does not allow both): the cost_diversity rate rises with the decades by which the cost diversity has fallen.
# Neither is a diversity rule of its own (they change how the rules of the rate work): the rule of at least one diversity mutation is
# the one of full6. 0.6.11 also fixed the parent diversity (it was NaN without a cost_diversity option, and nearly identical parents are
# now "the same parents" by a tolerance), so configurations with parent_diversity run differently than with 0.6.7.
# ---------------------------------------------------------------------------------------------------------------------------------------
def mutation_candidates_from_percentage(config: dict[str, Any]) -> int:
    """The number of mutation candidate solutions that GAdapt (GAOptions) makes of percentage_of_mutation_candidate_solutions."""
    c = complete_v5(config)
    population_size, immigration = int(c["population_size"]), int(c["immigration_number"])
    limit = round(population_size * (float(c["keep_elitism_percentage"]) / 100)) - immigration
    number = round((population_size / 2) * (float(c["percentage_of_mutation_candidate_solutions"]) / 100))
    while number >= limit:
        number -= 1
    return number


def _v11_parameters():
    rate_diversity = lambda c: bool(c["pmr_cost_diversity"] or c["pmr_columnar"])
    new_rate = (Parameter("pmr_lookback", "categorical", choices=BOOLEAN, active_if=rate_diversity),
                Parameter("population_mutation_rate_diversity_lookback", "int", 1, 100, log=True,
                          active_if=lambda c: bool(c.get("pmr_lookback"))),
                Parameter("pmr_cost_decades", "categorical", choices=BOOLEAN,
                          active_if=lambda c: bool(c["pmr_cost_diversity"] and not c.get("pmr_lookback"))),
                Parameter("population_mutation_rate_cost_decades", "float", 2.0, 64.0, log=True,
                          active_if=lambda c: bool(c.get("pmr_cost_decades"))))
    out = []
    for p in PARAMETERS_FULL7:
        if p.name == "percentage_of_mutation_candidate_solutions":
            p = Parameter("number_of_mutation_candidate_solutions", "int", 1, 128, log=True)
        out.append(p)
        if p.name == "pmr_strict":
            out.extend(new_rate)
    return tuple(out)


PARAMETERS_FULL7_0611: tuple[Parameter, ...] = _v11_parameters()


def to_full7_0611(config: dict[str, Any]) -> dict[str, Any]:
    """A configuration of an earlier space written with the parameters of full7-0611 (the number instead of the percentage)."""
    if config.get("number_of_mutation_candidate_solutions") is not None:
        return dict(config)
    out = {k: v for k, v in config.items() if k != "percentage_of_mutation_candidate_solutions"}
    out["number_of_mutation_candidate_solutions"] = mutation_candidates_from_percentage(config)
    return out


# the baseline of the space: the one of full7 (the defaults of gadapt 0.6.0), with the number that GAdapt makes of its percentage (8)
BASELINE_FULL7_0611: dict[str, Any] = to_full7_0611({**BASELINE_V5, **V7_BASELINE_ONLY, **V11_BASELINE_ONLY})


def full7_0611_violation(config: dict[str, Any]) -> Optional[str]:
    """Why the configuration breaks a rule of the full7-0611 space (no diversity rule, or more mutation candidate solutions than GAdapt
    accepts without the lookback), or None."""
    violation = diversity_violation(config)
    if violation:
        return violation
    c = complete_v5(config)
    number = c["number_of_mutation_candidate_solutions"]
    if number is not None and not _rate_lookback_on(c):
        limit = round(int(c["population_size"]) * (float(c["keep_elitism_percentage"]) / 100)) - int(c["immigration_number"])
        if int(number) > limit:
            return (f"rejected: number_of_mutation_candidate_solutions {number} is above the kept candidate solutions minus the "
                    f"immigration ({limit}), and the lookback is off")
    return None


# ---------------------------------------------------------------------------------------------------------------------------------------
# The "full7-0612" space, for gadapt >= 0.6.12: full7-0611 with the "same_parents" mutation selection, which must be used (the question is
# whether it helps), alone or with random and/or parent_diversity, and same_parents_tolerance (1e-10 - 0.3, log): the highest mean difference
# of the values of the parents (relative to the range of each variable) at which they count as the same. must_mutate_for_same_parents is
# tuned with it (True: every offspring of the same parents is mutated, even above the number).
# ---------------------------------------------------------------------------------------------------------------------------------------
SAME_PARENTS_SELECTIONS = ("same_parents", "same_parents, random", "same_parents, parent_diversity",
                           "same_parents, parent_diversity, random")


def _v12_parameters():
    from dataclasses import replace

    out = []
    for p in PARAMETERS_FULL7_0611:
        if p.name == "population_mutation_selection":
            p = replace(p, choices=SAME_PARENTS_SELECTIONS)
        if p.name == "must_mutate_for_same_parents":
            p = replace(p, active_if=None)
            out.append(p)
            out.append(Parameter("same_parents_tolerance", "float", 1e-10, 0.3, log=True))
            continue
        out.append(p)
    return tuple(out)


PARAMETERS_FULL7_0612: tuple[Parameter, ...] = _v12_parameters()
BASELINE_FULL7_0612: dict[str, Any] = {**BASELINE_FULL7_0611, **V12_BASELINE_ONLY, "population_mutation_selection": "same_parents"}


def full7_0612_violation(config: dict[str, Any]) -> Optional[str]:
    """Why the configuration breaks a rule of the full7-0612 space: the one of full7-0611, or no same_parents in the selection."""
    violation = full7_0611_violation(config)
    if violation:
        return violation
    if not _has(complete_v5(config), "population_mutation_selection", "same_parents"):
        return "rejected: population_mutation_selection needs same_parents"
    return None


# ---------------------------------------------------------------------------------------------------------------------------------------
# The "full8-0613" space, for gadapt >= 0.6.13 (the user's request of 29.12.2026, non-separable and rotated functions): every option,
# tuned from the beginning, with the directional diversity mutation always on (directional_diversity_probability 0.1 - 1). It is full8 with
# the lookback or cost decades of the population mutation rate (0.6.11), the same_parents selection and its tolerance (0.6.12, optional
# here) and a population of 16 - 1024: directional diversity needs clearly more kept candidate solutions than variables. No other diversity
# rule is required.
# ---------------------------------------------------------------------------------------------------------------------------------------
SELECTIONS_0613 = (*SELECTION_CHOICES["population_mutation_selection"], *SAME_PARENTS_SELECTIONS)


def _v13_parameters():
    from dataclasses import replace

    parent = lambda c: _has(c, "population_mutation_selection", "parent_diversity")
    same = lambda c: _has(c, "population_mutation_selection", "same_parents")
    new_rate = tuple(p for p in PARAMETERS_FULL7_0611 if p.name in (
        "pmr_lookback", "population_mutation_rate_diversity_lookback", "pmr_cost_decades", "population_mutation_rate_cost_decades"))
    out = [Parameter("directional_diversity_probability", "float", 0.1, 1.0)]
    for p in PARAMETERS_FULL8:
        if p.name == "population_size":
            p = Parameter("population_size", "int", 16, 1024, log=True)
        elif p.name == "population_mutation_selection":
            p = replace(p, choices=SELECTIONS_0613)
        elif p.name == "must_mutate_for_same_parents":
            out.append(replace(p, active_if=lambda c: parent(c) or same(c)))
            out.append(Parameter("same_parents_tolerance", "float", 1e-10, 0.3, log=True, active_if=same))
            continue
        out.append(p)
        if p.name == "pmr_strict":
            out.extend(new_rate)
    return tuple(out)


PARAMETERS_FULL8_0613: tuple[Parameter, ...] = _v13_parameters()
# the defaults with the directional diversity, as the GAdapt README suggests to start: probability 1, population 100
BASELINE_FULL8_0613: dict[str, Any] = {**BASELINE_V5, **V7_BASELINE_ONLY, **V8_BASELINE_ONLY, **V11_BASELINE_ONLY, **V12_BASELINE_ONLY,
                                       "directional_diversity_probability": 1.0, "population_size": 100}
del BASELINE_FULL8_0613["number_of_mutation_candidate_solutions"]


def full8_0613_violation(config: dict[str, Any]) -> Optional[str]:
    """Why the configuration does not use the directional diversity, or None. GAdapt uses it only with at least 4 kept candidate
    solutions."""
    c = complete_v5(config)
    if not float(c["directional_diversity_probability"]) > 0:
        return "rejected: directional_diversity_probability is 0"
    if round(int(c["population_size"]) * (float(c["keep_elitism_percentage"]) / 100)) < 4:
        return "rejected: fewer than 4 kept candidate solutions, GAdapt would not use the directional diversity"
    return None


# ---------------------------------------------------------------------------------------------------------------------------------------
# The "full6-noas" space (the user's rules of 21.12.2026 for the 2-variable campaign): full6 without adaptive_step. Every configuration
# must still use at least one diversity mutation rule (full6_noas_violation), now without adaptive_step counting as one.
# ---------------------------------------------------------------------------------------------------------------------------------------
PARAMETERS_FULL6_NOAS: tuple[Parameter, ...] = _restricted(dict(dv_adaptive_step=(False,)))


def full6_noas_violation(config: dict[str, Any]) -> Optional[str]:
    """Why the configuration breaks a rule of the full6-noas space (adaptive_step, or no diversity rule), or None."""
    if complete_v5(config)["dv_adaptive_step"]:
        return "rejected: adaptive_step is not allowed"
    return diversity_violation(config)


# ---------------------------------------------------------------------------------------------------------------------------------------
# The "as3" space, for gadapt >= 0.6.9 (the user's rules of 25.12.2026, rotated BBOB functions): adaptive_step is mandatory in
# candidate_solution_mutation_rate (new in 0.6.9), candidate_solution_mutation_selection and decision_variable_mutation, and every other
# value of these options may be combined with it. Everything else is full6, except:
# - no diversity rule is required (as3_violation checks only the three adaptive steps);
# - the other mutators of the decision variables are suggested with adaptive_step (full6 uses it on its own);
# - candidate_solution_mutation_selection is one categorical whose choices all contain adaptive_step (csm_adaptive_step of full7 is not used);
# - percentage_of_mutation_decision_variables, the upper limit of the adaptive_step rate too, starts at 10%, 2 of 20 variables: with a
#   limit of 1 variable the adaptive_step rate can only ever mutate exactly 1, so it would do nothing;
# - the diversity-driven target of adaptive_step (as_diversity_target of full7) also with adaptive_step_diversity_lookback (gadapt 0.6.8):
#   the target follows the cost diversity relative to that many generations ago instead of the first population.
# ---------------------------------------------------------------------------------------------------------------------------------------
AS3_SELECTIONS = ("adaptive_step", "random, adaptive_step", "variable_columnar_diversity, adaptive_step",
                  "variable_columnar_diversity, random, adaptive_step")
AS3_MIN_PERCENTAGE = 10.0


def _as3_parameters():
    from dataclasses import replace

    target = lambda c: bool(c.get("as_diversity_target"))
    out = []
    for p in PARAMETERS_FULL6:
        if p.name == "candidate_solution_mutation_selection":  # the rate flags come right before it
            out.append(Parameter("csr_adaptive_step", "categorical", choices=(True,)))
            p = replace(p, choices=AS3_SELECTIONS)
        elif p.name == "percentage_of_mutation_decision_variables":
            p = replace(p, low=AS3_MIN_PERCENTAGE, active_if=None)
        elif p.name == "dv_adaptive_step":
            p = replace(p, choices=(True,))
        elif p.name in ("dv_columnar", "dv_cost_diversity", "dv_random"):
            p = replace(p, active_if=None)
        elif p.name == "dv_normal_distribution":
            p = replace(p, active_if=lambda c: not c["dv_cost_diversity"])
        out.append(p)
        if p.name == "adaptive_step_random_probability":
            out += [Parameter("as_diversity_target", "categorical", choices=BOOLEAN),
                    Parameter("adaptive_step_min_success_rate", "float", 0.01, 0.2, log=True, active_if=target),
                    Parameter("as_diversity_lookback", "categorical", choices=BOOLEAN, active_if=target),
                    Parameter("adaptive_step_diversity_lookback", "int", 1, 1000, log=True,
                              active_if=lambda c: target(c) and bool(c.get("as_diversity_lookback")))]
    return tuple(out)


PARAMETERS_AS3: tuple[Parameter, ...] = _as3_parameters()
# the defaults of full6 with the three adaptive steps: the rate and the mutator on their own, the selection with random (README)
BASELINE_AS3: dict[str, Any] = {
    **BASELINE_V5, **V7_BASELINE_ONLY, **AS3_BASELINE_ONLY,
    **dict(csr_adaptive_step=True, csr_columnar=False, csr_random=False, csr_strict=False,
           candidate_solution_mutation_selection="random, adaptive_step",
           dv_adaptive_step=True, **{flag: False for flag in DV_FLAGS_WITHOUT_ADAPTIVE_STEP}),
}


def as3_violation(config: dict[str, Any]) -> Optional[str]:
    """Why the configuration breaks a rule of the as3 space, or None."""
    c = complete_v5(config)
    if not c["csr_adaptive_step"]:
        return "rejected: candidate_solution_mutation_rate needs adaptive_step"
    if not (_has(c, "candidate_solution_mutation_selection", "adaptive_step") or c["csm_adaptive_step"]):
        return "rejected: candidate_solution_mutation_selection needs adaptive_step"
    if not c["dv_adaptive_step"]:
        return "rejected: decision_variable_mutation needs adaptive_step"
    if float(c["percentage_of_mutation_decision_variables"]) < AS3_MIN_PERCENTAGE:
        return f"rejected: percentage_of_mutation_decision_variables is below {AS3_MIN_PERCENTAGE:g}, the adaptive_step rate could not vary"
    return None


def is_v6_space(space: str) -> bool:
    """Whether the space is full6 or one of the spaces derived from it (full7, full8, as3, the diversity spaces, ...)."""
    return (space in ("full6", "full7", "full8", "dvdiv-pd", "full6-noas", "as3", "full7-pair", "full7-0611", "full7-0612",
                     "full8-0613")
            or space in DIVERSITY_SPACES)


# rules of a search space that a trial must keep, beyond what GAdapt accepts (infeasibility); a trial that breaks one gets the penalty score
SPACE_CONSTRAINTS: dict[str, Callable[[dict[str, Any]], Optional[str]]] = {"full6": diversity_violation, "full7": diversity_violation,
                                                                       "full8": diversity_violation, "dvdiv-pd": dvdiv_pd_violation,
                                                                       "full6-noas": full6_noas_violation, "as3": as3_violation,
                                                                       "full7-pair": pair_violation,
                                                                       "full7-0611": full7_0611_violation,
                                                                       "full7-0612": full7_0612_violation,
                                                                       "full8-0613": full8_0613_violation}


def space_violation(config: dict[str, Any], space: str) -> Optional[str]:
    constraint = SPACE_CONSTRAINTS.get(space)
    return constraint(config) if constraint else None


SEARCH_SPACES: dict[str, tuple[Parameter, ...]] = {"standard": PARAMETERS, "columnar": PARAMETERS_COLUMNAR, "full": PARAMETERS_FULL,
                                                   "full2": PARAMETERS_FULL2,
                                                   "full3": PARAMETERS_FULL3,
                                                   "full4": PARAMETERS_FULL4,
                                                   "full5": PARAMETERS_FULL5,
                                                   "full6": PARAMETERS_FULL6,
                                                   "full7": PARAMETERS_FULL7,
                                                   "full8": PARAMETERS_FULL8,
                                                   "dvdiv-pd": PARAMETERS_DVDIV_PD,
                                                   "full6-noas": PARAMETERS_FULL6_NOAS,
                                                   "as3": PARAMETERS_AS3,
                                                   "full7-pair": PARAMETERS_FULL7_PAIR,
                                                   "full7-0611": PARAMETERS_FULL7_0611,
                                                   "full7-0612": PARAMETERS_FULL7_0612,
                                                   "full8-0613": PARAMETERS_FULL8_0613,
                                                   **DIVERSITY_SPACES}


def is_full_space(space: str) -> bool:
    """Whether the search space is one of the full ones (operator flags and the like), not one of the earlier ones."""
    return space in ("full", "full2", "full3", "full4", "full5") or is_v6_space(space)


def suggest(trial, search_space: str = "standard") -> dict[str, Any]:
    """The configuration of an Optuna trial. A parameter that is not active (see Parameter.active_if) is not suggested."""
    config: dict[str, Any] = {}
    for p in SEARCH_SPACES[search_space]:
        if p.active_if is not None and not p.active_if(config):
            continue
        if p.kind == "int":
            config[p.name] = trial.suggest_int(p.name, int(p.low), int(p.high), log=p.log)
        elif p.kind == "float":
            config[p.name] = trial.suggest_float(p.name, p.low, p.high, log=p.log)
        else:
            config[p.name] = trial.suggest_categorical(p.name, list(p.choices))
    return config


_FULL_ONLY_NAMES = frozenset(FULL_PARAMETER_NAMES) - frozenset(PARAMETER_NAMES)


def is_full(config: dict[str, Any]) -> bool:
    """Whether the configuration uses the parameters of the full search space (the operator flags and the like)."""
    return any(name in _FULL_ONLY_NAMES for name in config)


def from_legacy(config: dict[str, Any]) -> dict[str, Any]:
    """The configuration with the four operator strings (population_mutation, ...) written as the operator flags of the full space."""
    out = {k: v for k, v in config.items() if k not in OPERATORS}
    for option, operators in OPERATORS.items():
        if option not in config:
            continue
        tokens = {t.strip() for t in str(config[option]).split(",")}
        for flag, token in operators:
            out[flag] = token in tokens
        if option == "crossover":
            out["crossover_type"] = ("blx" if "blx" in tokens else
                                     "uniform" if "uniform" in tokens and "blending" not in tokens else "blending")
    return out


def complete_full(config: dict[str, Any]) -> dict[str, Any]:
    """
    A configuration of the full space with every parameter it does not set at its baseline value. The configuration may use the
    operator strings of the earlier spaces (they are converted); the two ends of an adaptive crossover probability are put in order.
    """
    converted = from_legacy(config)
    unknown = set(converted) - set(FULL_PARAMETER_NAMES)
    if unknown:
        raise ValueError(f"unknown parameters: {', '.join(sorted(unknown))}")
    c = {**BASELINE_FULL, **converted}
    c["crossover_min_probability"], c["crossover_max_probability"] = sorted(
        (float(c["crossover_min_probability"]), float(c["crossover_max_probability"])))
    return c


def active_parameters(config: dict[str, Any], space: str = "full2") -> list[Parameter]:
    """The parameters of the space that matter in the (completed) configuration."""
    return [p for p in SEARCH_SPACES[space] if p.active_if is None or p.active_if(config)]


def _full_options(c: dict[str, Any]) -> dict[str, Any]:
    population_size = int(c["population_size"])
    elites = population_size - round(population_size * (1 - c["keep_elitism_percentage"] / 100))
    ratio = float(c["crossover_parents_ratio"])
    parents = -1 if ratio == 1.0 else min(population_size, max(2, round(elites * ratio)))  # -1: as many as the elite candidate solutions
    crossover = ", ".join([c["crossover_type"]] + [token for flag, token in OPERATORS["crossover"] if c[flag]])
    options: dict[str, Any] = dict(
        population_size=population_size, keep_elitism_percentage=float(c["keep_elitism_percentage"]),
        number_of_crossover_parents=parents, immigration_number=int(c["immigration_number"]), parent_selection=c["parent_selection"],
        percentage_of_mutation_candidate_solutions=float(c["percentage_of_mutation_candidate_solutions"]),
        percentage_of_mutation_decision_variables=float(c["percentage_of_mutation_decision_variables"]),
        parent_diversity_mutation_candidate_solution_sampling=c["parent_diversity_sampling"],
        must_mutate_for_same_parents=bool(c["must_mutate_for_same_parents"]),
        variable_columnar_diversity_mutation_decision_variable_sampling=c["columnar_diversity_sampling"],
        normal_distribution_mutation_min_std_dev=float(c["normal_distribution_mutation_min_std_dev"]),
        normal_distribution_mutation_max_std_dev=float(c["normal_distribution_mutation_max_std_dev"]),
        normal_distribution_mutation_min_std_dev_decay_generations=c["normal_distribution_mutation_min_std_dev_decay_generations"],
        mutation_focus_generations=c["mutation_focus_generations"],
        mutation_focus_exploration_probability=float(c["mutation_focus_exploration_probability"]),
        crossover=crossover, crossover_probability=float(c["crossover_probability"]),
        crossover_min_probability=float(c["crossover_min_probability"]), crossover_max_probability=float(c["crossover_max_probability"]),
        ensure_unique_individuals=False, logging=False,
    )
    if c["saturation_reset_enabled"]:
        options["saturation_to_reset"] = int(c["saturation_to_reset"])
    if c["crossover_type"] == "blx":  # the option exists since gadapt 0.5.8
        options["crossover_blx_alpha"] = float(c["crossover_blx_alpha"])
    for option, operators in OPERATORS.items():
        if option != "crossover":
            options[option] = ", ".join(token for flag, token in operators if c[flag])
    return options


def gadapt_options(config: dict[str, Any]) -> dict[str, Any]:
    """The tuned parameters and the fixed options: the keyword arguments of gadapt.ga.GA (without the termination)."""
    if is_v4(config):
        return _v4_options(complete_v4(config))
    if is_full(config):
        return _full_options(complete_full(config))
    unknown = set(config) - set(PARAMETER_NAMES)
    if unknown:
        raise ValueError(f"unknown parameters: {', '.join(sorted(unknown))}")
    return {**FIXED_OPTIONS, **config}


def complete(config: dict[str, Any]) -> dict[str, Any]:
    """A configuration with the parameters it does not set at their baseline values."""
    if is_v4(config):
        return complete_v4(config)
    if is_full(config):
        return complete_full(config)
    return {**BASELINE, **config}


def infeasibility(config: dict[str, Any]) -> Optional[str]:
    """
    Why GAdapt would reject the configuration, or None. GAdapt (ga_options.py) raises an error when the number of elite candidate
    solutions round(population_size x keep_elitism_percentage / 100) is not larger than the immigration number (it fails as well when
    the difference is 1, because no candidate solution can then be mutated), and when an option
    string (population_mutation, ...) has no operator. Such a configuration is not run: it gets the penalty score, which teaches the
    sampler to avoid the region.
    """
    c = complete(config)
    elite = round(c["population_size"] * (c["keep_elitism_percentage"] / 100))
    if elite - c["immigration_number"] <= 1:
        # GAdapt mutates at most elite - immigration - 1 candidate solutions; with 0 it fails (empty range), with a negative number it
        # raises an error
        return (f"infeasible: immigration_number {c['immigration_number']} is not at least 2 smaller than the number of elite candidate "
                f"solutions {elite} = round(population_size x keep_elitism_percentage / 100)")
    # with no new candidate solution per generation, round(population_size x (1 - keep_elitism_percentage / 100)) = 0, GAdapt never
    # evaluates anything and loops until its timeout (found as a trial that ran for hours: population 4, elitism 87.9 %)
    offspring = round(c["population_size"] * (1 - c["keep_elitism_percentage"] / 100))
    if offspring < 1:
        return (f"infeasible: round(population_size x (1 - keep_elitism_percentage / 100)) = {offspring} new candidate solutions per "
                f"generation, GAdapt would never finish")
    # GAdapt fails (empty range in randrange(1, 1)) when population_size x percentage_of_mutation_candidate_solutions / 100 is about 1 or
    # less, which only a small population can make (found with populations of 4-10; with 1.05 and below it failed, with 1.2 it did not)
    mutated = c["population_size"] * c["percentage_of_mutation_candidate_solutions"] / 100
    if mutated < 1.15:
        return (f"infeasible: population_size x percentage_of_mutation_candidate_solutions / 100 = {mutated:.2f} is below 1.15, "
                f"which makes GAdapt fail")
    if is_v4(config):
        return _v4_infeasibility(c)
    if is_full(config):
        for option, operators in OPERATORS.items():
            if option != "crossover" and not any(c[flag] for flag, _ in operators):
                return f"infeasible: no operator is chosen for {option}"
    return None
