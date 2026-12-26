"""
Scoring of a GAdapt configuration: GAdapt runs on every benchmark problem, with the evaluation budget of the settings, are
distributed over worker processes and combined into one number.

For every run the gap to the optimum is g = max(f_best - f*, FLOOR); a run that fails (GAdapt reports no success, or the
configuration or the function raises an error) counts as a gap of 10^PENALTY_LOG10. The score of a problem is the mean of log10(g)
over its runs, and the score of the configuration is the mean of the scores of ALL problems (lower is better): every function and
every number of variables counts the same, whatever the scale of its values. A configuration is therefore never optimized for a
single function; the score is the average number of orders of magnitude of the gap.

With the fixed-target scoring (settings.scoring == "target") a run that reaches the gap FLOOR after t of its B evaluations counts as the
gap FLOOR x t / B (below the floor), so that among the runs that solve a problem the faster ones score lower; the other runs count as
before. The cost function of the run is wrapped to find t, so this works for every strategy.

With the area scoring (settings.scoring == "area") a run that reaches the gap FLOOR counts as the gap FLOOR x A instead, A the area under
its convergence curve: the log10 of the best gap so far, clipped to [FLOOR, AREA_CEILING], over the evaluations, scaled to [0, 1]. A is
the mean, over the targets from AREA_CEILING down to FLOOR (uniform in log10), of the fraction of the budget the run needed to reach the
target, so it ranks the runs that solve a problem by how fast they converge all the way, not only by when they reach the last target.
A run that drops straight from above AREA_CEILING to FLOOR after t evaluations has A = t / B, as in the fixed-target scoring. The runs
that do not reach FLOOR count their final gap in both scorings: speed is only the tie-breaker of the runs that solve a problem.
"""
from __future__ import annotations

import gc
import multiprocessing
import os
import random
import time
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np

from gadapt_hpo.benchmarks.registry import Problem, get_problem, problems_for
from gadapt_hpo.errors import BudgetExceeded
from gadapt_hpo.search_space import complete, gadapt_options
from gadapt_hpo.strategies import get_strategy
from gadapt_hpo.settings import Settings

# gaps below this are "solved" (the usual target of BBOB/CEC) and are not told apart
GAP_FLOOR = 1e-8
# the easiest target of the area scoring: the convergence curve is clipped to [GAP_FLOOR, AREA_CEILING] (the target range of BBOB)
AREA_CEILING = 1e2
PENALTY_LOG10 = 6.0
# GAdapt stops a run after this many seconds (default 600 s), which would silently cut long runs; a run needs a minute or two at most,
# so a run that is still going after an hour is stuck (GAdapt reports a timeout as a success, which is turned into a failure below)
GADAPT_TIMEOUT_SECONDS = 3600


def run_gadapt(config: dict[str, Any], cost_function, bounds, budget: int, seed: int) -> float:
    """One GAdapt run (diversity mutation) with exactly the options of `config`; returns the best cost found."""
    from gadapt.ga import GA  # imported here so that worker processes and tests import it only when they run GAdapt

    random.seed(seed)
    np.random.seed(seed)
    ga = GA(cost_function=cost_function, exit_check="evaluations", max_evaluations=budget, timeout=GADAPT_TIMEOUT_SECONDS,
            **gadapt_options(complete(config)))
    for low, high in bounds:
        ga.add(min_value=low, max_value=high, step=None)
    results = ga.execute()
    if not results.success:
        raise RuntimeError(f"GAdapt reported no success: {results.message}")
    if "Timeout" in str(results.message):
        raise RuntimeError(f"GAdapt timed out after {GADAPT_TIMEOUT_SECONDS} s: {results.message}")
    if results.number_of_evaluations > budget:
        raise BudgetExceeded(f"{results.number_of_evaluations} evaluations exceed the budget {budget}")
    return float(results.min_cost)


def run_seed(settings: Settings, seed_offset: int, problem_index: int, run_index: int) -> int:
    return (settings.seed * 1_000_003 + seed_offset * 100_003 + problem_index * 1_009 + run_index) % (2 ** 31 - 1)


class TargetRecorder:
    """Wraps a cost function: counts its calls and remembers the call at which the gap first reached `floor`, and the convergence
    curve: (call, log10 of the gap clipped to [floor, AREA_CEILING]) at every call that lowered the clipped best gap so far."""

    def __init__(self, cost_function, optimum: float, floor: float = GAP_FLOOR):
        self.cost_function, self.optimum, self.floor = cost_function, optimum, floor
        self.calls = 0
        self.hit: Optional[int] = None
        self.curve: list[tuple[int, float]] = []
        self._low, self._high = float(np.log10(floor)), float(np.log10(AREA_CEILING))

    def __call__(self, x):
        value = self.cost_function(x)
        self.calls += 1
        gap = float(value) - self.optimum
        if self.hit is None:
            if gap <= self.floor:
                self.hit = self.calls
            level = self._high if not gap < AREA_CEILING else max(float(np.log10(gap)) if gap > 0 else self._low, self._low)
            if not self.curve or level < self.curve[-1][1]:
                self.curve.append((self.calls, level))
        return value

    def __deepcopy__(self, memo):
        # GAdapt deep-copies its options (GA.clone) before a run; like a plain function, the recorder must stay the same object
        return self


def target_gap(gap: float, hit: Optional[int], budget: int) -> float:
    """The gap of a run in the fixed-target scoring: FLOOR x t / B when it reached the floor after t evaluations, else the gap."""
    if gap > GAP_FLOOR:
        return gap
    t = min(max(hit if hit is not None else budget, 1), budget)  # a run reported as solved but never seen to reach it: at the end
    return GAP_FLOOR * t / budget


def convergence_area(curve: list[tuple[int, float]], budget: int, floor: float = GAP_FLOOR) -> float:
    """The area under a convergence curve of a run that reached `floor`, scaled to (0, 1]: the mean, over the targets from AREA_CEILING
    down to `floor` (uniform in log10), of the fraction of the budget the run needed to reach the target. `curve` is TargetRecorder.curve:
    (call, clipped log10 gap) at every call that lowered it; a run whose curve does not end at `floor` is taken to reach it at the end."""
    low, high = float(np.log10(floor)), float(np.log10(AREA_CEILING))
    points = [(min(max(call, 1), budget), level) for call, level in curve]
    if not points or points[-1][1] > low:
        points.append((budget, low))
    area, level_above = 0.0, high
    for call, level in points:  # the targets in [level, level_above) were first reached at this call
        area += call * (level_above - level)
        level_above = level
    return min(max(area / ((high - low) * budget), 1.0 / budget), 1.0)


def area_gap(gap: float, curve: list[tuple[int, float]], budget: int) -> float:
    """The gap of a run in the area scoring: FLOOR x A when it reached the floor (A: convergence_area), else the gap."""
    if gap > GAP_FLOOR:
        return gap
    return GAP_FLOOR * convergence_area(curve, budget)


def _task(args) -> tuple[str, Optional[float], Optional[str]]:
    """(problem name, gap or None when the run failed, error message). Runs in a worker process."""
    config, settings, problem_name, problem_index, run_index, seed_offset = args
    problem = get_problem(problem_name)
    try:
        cost_function = problem.cost_function(settings.function_transform, run_index % settings.instances)
        optimum = problem.optimum_of(cost_function)
        budget = settings.budget(problem.number_of_variables)
        scoring = getattr(settings, "scoring", "gap")
        if scoring in ("target", "area"):
            cost_function = TargetRecorder(cost_function, optimum)
        best = get_strategy(settings.strategy).run(config, cost_function, problem.bounds, budget,
                                                   run_seed(settings, seed_offset, problem_index, run_index))
        gap = best - optimum
        if scoring == "target":
            gap = target_gap(gap, cost_function.hit, budget)
        elif scoring == "area":
            gap = area_gap(gap, cost_function.curve, budget)
        return problem_name, gap, None
    except BudgetExceeded:
        raise
    except Exception as error:  # an invalid configuration, or the function raised an error
        return problem_name, None, f"{type(error).__name__}: {error}"


@dataclass
class ProblemScore:
    mean_log_gap: float
    mean_gap: float
    median_gap: float
    runs: int
    failures: int

    def to_dict(self) -> dict:
        return dict(mean_log_gap=self.mean_log_gap, mean_gap=self.mean_gap, median_gap=self.median_gap, runs=self.runs,
                    failures=self.failures)


@dataclass
class Evaluation:
    score: float
    problems: dict[str, ProblemScore]
    failures: int
    errors: list[str]
    seconds: float


def log_gap(gap: Optional[float], floor: float = GAP_FLOOR) -> float:
    """log10 of the gap, floored; a failed run (None) is a penalty."""
    if gap is None:
        return PENALTY_LOG10
    return float(np.log10(max(gap, floor)))


# the floor of the fixed-target scoring: the gaps below GAP_FLOOR are already FLOOR x t / B >= GAP_FLOOR / B > 0
TARGET_FLOOR = 1e-300


def summarize(problem_names: list[str], outcomes: list[tuple[str, Optional[float], Optional[str]]], seconds: float = 0.0,
              floor: float = GAP_FLOOR) -> Evaluation:
    per_problem: dict[str, list[Optional[float]]] = {name: [] for name in problem_names}
    errors: list[str] = []
    for name, gap, error in outcomes:
        per_problem[name].append(gap)
        if error and error not in errors and len(errors) < 5:
            errors.append(error)
    scores = {}
    for name, gaps in per_problem.items():
        values = [g for g in gaps if g is not None]
        scores[name] = ProblemScore(
            mean_log_gap=float(np.mean([log_gap(g, floor) for g in gaps])),
            mean_gap=float(np.mean([max(g, floor) for g in values])) if values else float("nan"),
            median_gap=float(np.median([max(g, floor) for g in values])) if values else float("nan"),
            runs=len(gaps), failures=sum(g is None for g in gaps))
    return Evaluation(score=float(np.mean([s.mean_log_gap for s in scores.values()])), problems=scores,
                      failures=sum(s.failures for s in scores.values()), errors=errors, seconds=seconds)


class Evaluator:
    """Scores configurations on the problems of `settings`, with a pool of `workers` processes that lives as long as the evaluator."""

    def __init__(self, settings: Settings, workers: int = 1):
        self.settings = settings
        self.problems: list[Problem] = problems_for(settings)
        self.workers = max(1, workers if workers > 0 else (os.cpu_count() or 1))
        self._pool = None

    def __enter__(self) -> "Evaluator":
        if self.workers > 1:
            context = multiprocessing.get_context("fork" if "fork" in multiprocessing.get_all_start_methods() else None)
            # Freeze the objects of this process before forking: a worker whose garbage collector finalized an inherited SQLite
            # connection of the study crashed (SIGSEGV in sqlite3Close), and the pool then waited for its result for ever.
            gc.collect()
            gc.freeze()
            self._pool = context.Pool(self.workers)
        return self

    def __exit__(self, *exc) -> None:
        if self._pool is not None:
            self._pool.terminate()
            self._pool.join()
            self._pool = None

    def tasks(self, config: dict[str, Any], seed_offset: int, runs_per_problem: Optional[int] = None) -> list[tuple]:
        runs = runs_per_problem or self.settings.runs_per_problem
        tasks = [(config, self.settings, problem.name, index, run, seed_offset)
                 for index, problem in enumerate(self.problems) for run in range(runs)]
        # the longest runs first, so that the workers finish together
        tasks.sort(key=lambda t: -self.settings.budget(get_problem(t[2]).number_of_variables))
        return tasks

    def outcomes(self, config: dict[str, Any], seed_offset: int = 0, runs_per_problem: Optional[int] = None) -> list[tuple]:
        """The raw result of every run: (problem name, gap or None when the run failed, error message)."""
        tasks = self.tasks(config, seed_offset, runs_per_problem)
        if self._pool is None:
            return [_task(t) for t in tasks]
        return self._pool.map(_task, tasks, chunksize=1)

    def evaluate(self, config: dict[str, Any], seed_offset: int = 0, runs_per_problem: Optional[int] = None) -> Evaluation:
        """The score of a configuration; `seed_offset` selects the seeds of its runs (the same offset gives the same runs)."""
        start = time.perf_counter()
        reason = get_strategy(self.settings.strategy).infeasibility(config)
        if reason is not None:  # GAdapt would reject it: not run, the maximal penalty
            runs = runs_per_problem or self.settings.runs_per_problem
            penalty = {p.name: ProblemScore(PENALTY_LOG10, 10 ** PENALTY_LOG10, 10 ** PENALTY_LOG10, runs, runs) for p in self.problems}
            return Evaluation(score=PENALTY_LOG10, problems=penalty, failures=runs * len(self.problems), errors=[reason],
                              seconds=time.perf_counter() - start)
        outcomes = self.outcomes(config, seed_offset, runs_per_problem)
        floor = TARGET_FLOOR if self.settings.scoring in ("target", "area") else GAP_FLOOR
        return summarize([p.name for p in self.problems], outcomes, time.perf_counter() - start, floor)
