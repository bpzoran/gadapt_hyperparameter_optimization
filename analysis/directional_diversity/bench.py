"""
Held-out test of directional_diversity_probability (GAdapt, after 0.6.12) on functions and seeds that no choice was made with.

    python analysis/directional_diversity/bench.py run <section> [workers]     sections: see SECTIONS; a rerun skips the finished runs
    python analysis/directional_diversity/bench.py show <section>

GADAPT_PATH and GADAPT_EXPERIMENTS_PATH are the checkouts of gadapt and gadapt_experiments (default: the sibling projects). The section "bbob"
needs the package coco-experiment. A job is (kind, base, options as JSON, function, run, seed offset, number of variables, evaluations per variable).
"""
import importlib
import importlib.util
import json
import math
import os
import random
import sys
import time
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
GADAPT = os.environ.get("GADAPT_PATH", str(PROJECT.parents[1] / "gadapt_project" / "gadapt"))
EXPERIMENTS = os.environ.get("GADAPT_EXPERIMENTS_PATH", str(PROJECT.parents[1] / "gadapt_experiments_project" / "gadapt_experiments"))
sys.path[:0] = [GADAPT, str(PROJECT), EXPERIMENTS]
os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np

from gadapt.ga import GA
from gadapt.operations.mutation.directional_diversity import DirectionalDiversity
from gadapt_hpo.evaluation import TargetRecorder, area_gap

SEPARABLE = ["sphere", "rastrigin", "styblinski_tang", "high_conditioned_elliptic", "levy"]
NON_SEPARABLE = ["rosenbrock", "ackley", "griewank", "schwefel_1_2", "expanded_schaffer_f6"]
FUNCTIONS = SEPARABLE + NON_SEPARABLE
ROTATED_BBOB = [str(i) for i in (6, 7, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 21, 22, 23, 24)]
HARD = ["high_conditioned_elliptic", "rosenbrock", "griewank", "schwefel_1_2"]
# configuration files of gadapt_experiments
BASES = {"default": None, "t90": "rotated_functions_20d", "t78": "non_separable_functions_20d"}


def options(probability=None, **others):
    return json.dumps(others if probability is None else dict(directional_diversity_probability=probability, **others))


def jobs(kind, base, arms, functions, runs, offset, n=20, evaluations=2000):
    return [(kind, base, arm, f, r, offset, n, evaluations) for r in range(runs) for f in functions for arm in arms]


DEFAULT_ARMS = [options(), options(population_size=100), options(1, population_size=100)]
SECTIONS = {
    # the published shifted and rotated functions; _nodir is the control without direction (see _update)
    "rot": jobs("shifted_rotated", "t90", [options(), options(0.8), options(0.8, _nodir=1)], FUNCTIONS, 15, 77),
    "non": jobs("shifted", "t90", [options(), options(0.8)], NON_SEPARABLE, 15, 78) + jobs("shifted", "t78", [options()], NON_SEPARABLE, 15, 78),
    "dflt": jobs("shifted_rotated", "default", DEFAULT_ARMS, FUNCTIONS, 10, 79) + jobs("shifted", "default", DEFAULT_ARMS, FUNCTIONS, 10, 79),
    "bbob": jobs("bbob", "t90", [options(), options(0.8)], ROTATED_BBOB, 8, 80),
    "d50": jobs("shifted_rotated", "t90", [options(), options(0.8)], FUNCTIONS, 4, 81, 50, 1000),
    # does the number of variables or the smaller budget explain "d50"?
    "d50full": jobs("shifted_rotated", "t90", [options(), options(0.8)], HARD, 3, 82, 50, 2000)
    + jobs("shifted_rotated", "default", [options(population_size=150), options(1, population_size=150)], HARD, 3, 82, 50, 2000),
    "d10": jobs("shifted_rotated", "default", DEFAULT_ARMS, FUNCTIONS, 6, 83, 10, 2000),
}

_library_update = DirectionalDiversity.update
_without_direction = False


def _update(self, population):
    """The control: every decision variable keeps its own spread, but they are drawn independently"""
    _library_update(self, population)
    if _without_direction and self._deviations is not None:
        self._deviations = np.diag(np.sqrt((self._deviations ** 2).sum(axis=0)))


DirectionalDiversity.update = _update


def base_options(name):
    if BASES[name] is None:
        return {}
    path = Path(EXPERIMENTS, "research_experiments", "settings", "gadapt_configs", BASES[name] + ".py")
    spec = importlib.util.spec_from_file_location(BASES[name], path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return dict(module.GADAPT_PARAMETERS)


def problem(kind, function, n, run):
    """The cost function, its known minimum and the bounds"""
    if kind == "bbob":
        from gadapt_hpo.benchmarks import bbob

        cost = bbob.BbobFunction(int(function), n, 300 + run)
        return cost, cost.optimum, [tuple(bbob.BOUNDS)] * n
    from research_experiments.functions.transformed import DEFAULT_BOUNDS, make_transformed_function

    name = function + "_func"
    bounds = [DEFAULT_BOUNDS[name]] * n
    cost = make_transformed_function(getattr(importlib.import_module("research_experiments.functions." + function), name), name, kind, bounds)
    return cost, float(cost(cost.shift)), bounds


def execute(job):
    global _without_direction
    kind, base, arm, function, run, offset, n, evaluations = job
    cost, optimum, bounds = problem(kind, function, n, run)
    parameters = {**base_options(base), **json.loads(arm)}
    _without_direction = bool(parameters.pop("_nodir", 0))
    budget = n * evaluations
    recorder = TargetRecorder(cost, optimum)
    number = int(function) if kind == "bbob" else FUNCTIONS.index(function)
    seed = (offset * 100003 + number * 1009 + run) % (2 ** 31 - 1)  # the same for all arms: paired runs
    random.seed(seed)
    np.random.seed(seed)
    start = time.time()
    ga = GA(cost_function=recorder, exit_check="evaluations", max_evaluations=budget, timeout=3600, **parameters)
    for low, high in bounds:
        ga.add(min_value=float(low), max_value=float(high), step=None)
    results = ga.execute()
    if not results.success:
        raise RuntimeError(f"{job}: {results.message}")
    gap = float(results.min_cost) - optimum
    return dict(a=list(job), gap=gap, area=area_gap(gap, recorder.curve, budget), t=round(time.time() - start, 1))


def run_section(section, workers):
    path = HERE / "out" / f"{section}.jsonl"
    finished = {json.dumps(json.loads(line)["a"]) for line in open(path)} if path.exists() else set()
    left = [j for j in SECTIONS[section] if json.dumps(list(j)) not in finished]
    print(len(left), "runs")
    with Pool(workers) as pool, open(path, "a") as out:
        for record in pool.imap_unordered(execute, left, chunksize=1):
            out.write(json.dumps(record) + "\n")
            out.flush()


def show(section):
    """Per base and arm: the mean log10 area gap; and against the base without the option, or with the same population size, the difference
    with a 95 % bootstrap interval (over the runs of each function), runs better / worse and Wilcoxon over the functions"""
    from scipy.stats import wilcoxon

    cells = {}
    for line in open(HERE / "out" / f"{section}.jsonl"):
        record = json.loads(line)
        kind, base, arm, function, run, *_ = record["a"]
        cells.setdefault((kind, base), {}).setdefault(arm, {})[function, run] = (math.log10(max(record["area"], 1e-10)), record["t"])
    for cell, arms in cells.items():
        functions = list(dict.fromkeys(f for f, _ in next(iter(arms.values()))))
        print("\n##", *cell, "|", len(next(iter(arms.values()))) // len(functions), "runs per function |", *functions)
        for arm, runs in arms.items():
            means = [np.mean([v[0] for (f, _), v in runs.items() if f == name]) for name in functions]
            print(f"{arm:75s} {np.mean(means):6.2f} |", *(f"{m:6.2f}" for m in means), f"| {np.mean([v[1] for v in runs.values()]):.0f} s")
            given = json.loads(arm)
            for key in ("population_size", None):
                reference = json.dumps({key: given[key]} if key in given else {})
                if reference == arm or reference not in arms or (key and key not in given):
                    continue
                other = arms[reference]
                pairs = [np.array([runs[k][0] - other[k][0] for k in runs if k[0] == name and k in other]) for name in functions]
                rng = np.random.default_rng(0)
                boot = np.mean([rng.choice(p, (5000, len(p))).mean(axis=1) for p in pairs], axis=0)
                low, high = np.percentile(boot, [2.5, 97.5])
                flat, mean = np.concatenate(pairs), [p.mean() for p in pairs]
                print(f"    against {reference}: {np.mean(mean):+.2f} ({low:+.2f} to {high:+.2f}), runs better/worse {(flat < -1e-9).sum()}/"
                      f"{(flat > 1e-9).sum()}, functions {sum(m < 0 for m in mean)}/{sum(m > 0 for m in mean)}, p = {wilcoxon(mean).pvalue:.2g}; per function",
                      *(f"{m:+.2f}" for m in mean))


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run_section(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 14)
    else:
        show(sys.argv[2])
