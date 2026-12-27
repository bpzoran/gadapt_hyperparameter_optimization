"""
The benchmark functions of the gadapt_experiments project (copied unchanged into benchmarks/functions/), with the bounds of
their use cases, and the problems (function + number of variables) the optimization runs on.

| key                         | variables          | bounds        | optimum f*                                  |
|-----------------------------|--------------------|---------------|---------------------------------------------|
| sphere                      | scalable           | [-5.12, 5.12] | 0                                           |
| rosenbrock                  | scalable           | [0.5, 1.5]    | 0                                           |
| rastrigin                   | scalable           | [-5.12, 5.12] | 0                                           |
| ackley                      | scalable           | [-4, 4]       | 0                                           |
| griewank                    | scalable           | [-50, 50]     | 0                                           |
| styblinski_tang             | scalable           | [-5, 5]       | -39.16616570377142 x n                      |
| schwefel_1_2                | scalable           | [-100, 100]   | 0                                           |
| expanded_schaffer_f6        | scalable           | [-100, 100]   | 0                                           |
| high_conditioned_elliptic   | scalable           | [-100, 100]   | 0                                           |
| levy                        | scalable           | [-10, 10]     | 0 (at x_i = 1)                              |
| zakharov                    | scalable           | [-5, 10]      | 0                                           |
| powell                      | multiple of 4      | [-4, 5]       | 0                                           |
| brown                       | scalable           | [-1, 4]       | 0                                           |
| salomon                     | scalable           | [-100, 100]   | 0                                           |
| happy_cat                   | scalable           | [-2, 2]       | 0 (at x_i = -1)                             |
| schwefel_2_21               | scalable           | [-100, 100]   | 0                                           |
| beale                       | 2                  | [-4.5, 4.5]   | 0                                           |
| himmelblau                  | 2                  | [-6, 6]       | 0                                           |
| booth                       | 2                  | [-10, 10]     | 0                                           |
| separated_trig_arithmetic   | 5                  | per variable  | best found (reference_optima.json)          |
| highly_coupled_trigonometric| 7                  | per variable  | best found (reference_optima.json)          |
| moderately_coupled_trigonometric | 8             | per variable  | best found (reference_optima.json)          |

zakharov ... schwefel_2_21 are additional non-separable functions (added 26.12.2026) in EXTRA_BENCHMARKS: available by name, not among the defaults.

The trigonometric functions have no known optimum; their f* is the best value found by gadapt_hpo.benchmarks.reference (many runs
of SciPy differential evolution), so their gap is a gap to the best known value.

The BBOB functions of COCO (keys bbob_f1 ... bbob_f24, see bbob.py) are in BBOB_BENCHMARKS: available by name, not among the defaults.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from typing import Callable, Optional

from gadapt_hpo.benchmarks import bbob
from gadapt_hpo.benchmarks.functions.ackley import ackley_func
from gadapt_hpo.benchmarks.functions.beale import beale_func
from gadapt_hpo.benchmarks.functions.booth import booth_func
from gadapt_hpo.benchmarks.functions.brown import brown_func
from gadapt_hpo.benchmarks.functions.expanded_schaffer_f6 import expanded_schaffer_f6_func
from gadapt_hpo.benchmarks.functions.griewank import griewank_func
from gadapt_hpo.benchmarks.functions.happy_cat import happy_cat_func
from gadapt_hpo.benchmarks.functions.high_conditioned_elliptic import high_conditioned_elliptic_func
from gadapt_hpo.benchmarks.functions.highly_coupled_trigonometric import highly_coupled_trigonometric_func
from gadapt_hpo.benchmarks.functions.himmelblau import himmelblau_func
from gadapt_hpo.benchmarks.functions.levy import levy_func
from gadapt_hpo.benchmarks.functions.moderately_coupled_trigonometric import moderately_coupled_trigonometric_func
from gadapt_hpo.benchmarks.functions.powell import powell_func
from gadapt_hpo.benchmarks.functions.rastrigin import rastrigin_func
from gadapt_hpo.benchmarks.functions.rosenbrock import rosenbrock_func
from gadapt_hpo.benchmarks.functions.salomon import salomon_func
from gadapt_hpo.benchmarks.functions.schwefel_1_2 import schwefel_1_2_func
from gadapt_hpo.benchmarks.functions.schwefel_2_21 import schwefel_2_21_func
from gadapt_hpo.benchmarks.functions.separated_trig_arithmetic import separated_trig_arithmetic_func
from gadapt_hpo.benchmarks.functions.sphere import sphere_func
from gadapt_hpo.benchmarks.functions.styblinski_tang import styblinski_tang_func
from gadapt_hpo.benchmarks.functions.zakharov import zakharov_func
from gadapt_hpo.benchmarks.transforms import TransformedFunction, make_transformed_function
from gadapt_hpo.settings import MAX_DIMENSION, Settings

STYBLINSKI_TANG_PER_VARIABLE = -39.16616570377142  # 0.5 * (x^4 - 16 x^2 + 5 x) at x = -2.903534
REFERENCE_OPTIMA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "reference_optima.json")


@dataclass(frozen=True)
class Benchmark:
    """A benchmark function with its search box."""
    key: str
    title: str
    function: Callable
    # scalable functions: the same (low, high) for every variable; the others: the bounds of their variables
    scalable_bounds: Optional[tuple[float, float]] = None
    fixed_bounds: Optional[tuple[tuple[float, float], ...]] = None
    # optimum of the function per variable, where the function can be shifted/rotated (the scalable functions with a known optimum)
    x_base: Optional[float] = None
    # f* as a function of the number of variables, None: from reference_optima.json
    optimum: Optional[Callable[[int], float]] = None
    # the number of a BBOB function (its cost function and its optimum depend on the instance), None for the other functions
    bbob_function: Optional[int] = None

    @property
    def scalable(self) -> bool:
        return self.scalable_bounds is not None

    @property
    def transformable(self) -> bool:
        return self.scalable and self.x_base is not None

    def bounds(self, number_of_variables: int) -> list[tuple[float, float]]:
        if self.scalable:
            return [self.scalable_bounds] * number_of_variables
        if number_of_variables != len(self.fixed_bounds):
            raise ValueError(f"{self.key} has {len(self.fixed_bounds)} variables, not {number_of_variables}")
        return list(self.fixed_bounds)

    def known_optimum(self, number_of_variables: int) -> float:
        if self.bbob_function is not None:
            raise ValueError(f"the optimum of {self.key} depends on the instance (Problem.optimum_of)")
        if self.optimum is not None:
            return float(self.optimum(number_of_variables))
        references = load_reference_optima()
        if self.key not in references:
            raise KeyError(f"No reference optimum of {self.key}; run: python -m gadapt_hpo reference")
        return float(references[self.key])


_PI = math.pi

BENCHMARKS: dict[str, Benchmark] = {b.key: b for b in (
    Benchmark("sphere", "Sphere", sphere_func, scalable_bounds=(-5.12, 5.12), x_base=0.0, optimum=lambda n: 0.0),
    Benchmark("rosenbrock", "Rosenbrock", rosenbrock_func, scalable_bounds=(0.5, 1.5), x_base=1.0, optimum=lambda n: 0.0),
    Benchmark("rastrigin", "Rastrigin", rastrigin_func, scalable_bounds=(-5.12, 5.12), x_base=0.0, optimum=lambda n: 0.0),
    Benchmark("ackley", "Ackley", ackley_func, scalable_bounds=(-4.0, 4.0), x_base=0.0, optimum=lambda n: 0.0),
    Benchmark("griewank", "Griewank", griewank_func, scalable_bounds=(-50.0, 50.0), x_base=0.0, optimum=lambda n: 0.0),
    Benchmark("styblinski_tang", "Styblinski-Tang", styblinski_tang_func, scalable_bounds=(-5.0, 5.0), x_base=-2.903534,
              optimum=lambda n: STYBLINSKI_TANG_PER_VARIABLE * n),
    Benchmark("schwefel_1_2", "Schwefel 1.2", schwefel_1_2_func, scalable_bounds=(-100.0, 100.0), x_base=0.0, optimum=lambda n: 0.0),
    Benchmark("expanded_schaffer_f6", "Expanded Schaffer F6", expanded_schaffer_f6_func, scalable_bounds=(-100.0, 100.0), x_base=0.0,
              optimum=lambda n: 0.0),
    Benchmark("high_conditioned_elliptic", "High-Conditioned Elliptic", high_conditioned_elliptic_func, scalable_bounds=(-100.0, 100.0),
              x_base=0.0, optimum=lambda n: 0.0),
    Benchmark("levy", "Levy", levy_func, scalable_bounds=(-10.0, 10.0), x_base=1.0, optimum=lambda n: 0.0),
    Benchmark("beale", "Beale", beale_func, fixed_bounds=((-4.5, 4.5),) * 2, optimum=lambda n: 0.0),
    Benchmark("himmelblau", "Himmelblau", himmelblau_func, fixed_bounds=((-6.0, 6.0),) * 2, optimum=lambda n: 0.0),
    Benchmark("booth", "Booth", booth_func, fixed_bounds=((-10.0, 10.0),) * 2, optimum=lambda n: 0.0),
    Benchmark("separated_trig_arithmetic", "Separated Trig Arithmetic", separated_trig_arithmetic_func,
              fixed_bounds=((1.0, 4.0), (37.0, 40.0), (78.0, 88.0), (-5.0, 4.0), (0.0, 100.0))),
    Benchmark("highly_coupled_trigonometric", "Highly Coupled Trigonometric", highly_coupled_trigonometric_func,
              fixed_bounds=((1.0, 4.0), (37.0, 40.0), (78.0, 88.0), (-5.0, 4.0), (1.0, 100.0), (1.0, 4.0), (-1.0, 0.01))),
    Benchmark("moderately_coupled_trigonometric", "Moderately Coupled Trigonometric", moderately_coupled_trigonometric_func,
              fixed_bounds=((0.0, _PI), (0.0, _PI), (0.0, 200.0), (0.0, _PI), (0.0, _PI), (0.0, 200.0), (0.0, _PI), (0.0, 200.0))),
)}

BBOB_BENCHMARKS: dict[str, Benchmark] = {f"bbob_f{i}": Benchmark(f"bbob_f{i}", f"BBOB f{i} {name}", None, scalable_bounds=bbob.BOUNDS,
                                                                bbob_function=i) for i, name in bbob.NAMES.items()}
# additional non-separable functions (26.12.2026): available by name, not among the defaults, so no study changes its functions
EXTRA_BENCHMARKS: dict[str, Benchmark] = {b.key: b for b in (
    Benchmark("zakharov", "Zakharov", zakharov_func, scalable_bounds=(-5.0, 10.0), x_base=0.0, optimum=lambda n: 0.0),
    Benchmark("powell", "Powell", powell_func, scalable_bounds=(-4.0, 5.0), x_base=0.0, optimum=lambda n: 0.0),
    Benchmark("brown", "Brown", brown_func, scalable_bounds=(-1.0, 4.0), x_base=0.0, optimum=lambda n: 0.0),
    Benchmark("salomon", "Salomon", salomon_func, scalable_bounds=(-100.0, 100.0), x_base=0.0, optimum=lambda n: 0.0),
    Benchmark("happy_cat", "Happy Cat", happy_cat_func, scalable_bounds=(-2.0, 2.0), x_base=-1.0, optimum=lambda n: 0.0),
    Benchmark("schwefel_2_21", "Schwefel 2.21", schwefel_2_21_func, scalable_bounds=(-100.0, 100.0), x_base=0.0, optimum=lambda n: 0.0),
)}
ALL_BENCHMARKS: dict[str, Benchmark] = {**BENCHMARKS, **EXTRA_BENCHMARKS, **BBOB_BENCHMARKS}


def load_reference_optima() -> dict[str, float]:
    if not os.path.exists(REFERENCE_OPTIMA_PATH):
        return {}
    with open(REFERENCE_OPTIMA_PATH) as f:
        return json.load(f)


@dataclass(frozen=True)
class Problem:
    """A benchmark function with a number of variables: the unit that is scored."""
    benchmark: Benchmark
    number_of_variables: int

    @property
    def name(self) -> str:
        return f"{self.benchmark.key}-{self.number_of_variables}"

    @property
    def bounds(self) -> list[tuple[float, float]]:
        return self.benchmark.bounds(self.number_of_variables)

    @property
    def optimum(self) -> float:
        return self.benchmark.known_optimum(self.number_of_variables)

    def optimum_of(self, cost_function: Callable) -> float:
        """The optimum of a cost function made by cost_function(); only the BBOB functions have a different one per instance."""
        return cost_function.optimum if self.benchmark.bbob_function is not None else self.optimum

    def cost_function(self, function_transform: str, instance: int) -> Callable:
        """The cost function of run number `instance`: the original function, or its transformed instance (where it can be)."""
        if self.benchmark.bbob_function is not None:
            return bbob.make_bbob_function(self.benchmark.bbob_function, self.number_of_variables, instance)
        if function_transform == "none" or not self.benchmark.transformable:
            return self.benchmark.function
        return make_transformed_function(self.benchmark.function, self.benchmark.key, function_transform, self.bounds,
                                         self.benchmark.x_base, instance)


def problems_for(settings: Settings) -> list[Problem]:
    """The problems of an optimization: every selected function; the scalable ones for each of the dimensions."""
    keys = settings.functions if settings.functions is not None else tuple(BENCHMARKS)
    unknown = [k for k in keys if k not in ALL_BENCHMARKS]
    if unknown:
        raise ValueError(f"unknown benchmark function(s) {', '.join(unknown)}; available: {', '.join(ALL_BENCHMARKS)}")
    problems = []
    for key in keys:
        benchmark = ALL_BENCHMARKS[key]
        if benchmark.bbob_function is not None and (bad := set(settings.dimensions) - set(bbob.DIMENSIONS)):
            raise ValueError(f"the BBOB functions have {bbob.DIMENSIONS} variables, not {sorted(bad)}")
        if benchmark.scalable:
            for n in settings.dimensions:
                if n > MAX_DIMENSION:
                    raise ValueError(f"at most {MAX_DIMENSION} variables are supported")
                problems.append(Problem(benchmark, n))
        else:
            problems.append(Problem(benchmark, len(benchmark.fixed_bounds)))
    return problems


def get_problem(name: str) -> Problem:
    """Problem from its name, e.g. "rastrigin-50"."""
    key, _, n = name.rpartition("-")
    return Problem(ALL_BENCHMARKS[key], int(n))
