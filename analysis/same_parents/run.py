"""Paired test of the "same_parents" mutation selection of gadapt 0.6.12: which offspring are mutated changes, everything else stays.

Bases, on the same seeds for every arm:
  B32, B128, T254  as in analysis/rate_rules (population 32 / 128 / 254; 16 / 64 / 60 offspring per generation). The population mutation
                   rate is a constant share of the offspring (strict), so that selections can be compared at the same amount.
                   Arms: rand10..rand100 (random selection, the control curve), and same{25,50,75}_t{tolerance}_{m|n}: same_parents
                   selection, tolerance 0 / 5e-9 / 1e-3 / 3e-2, must_mutate_for_same_parents True (m: it may mutate more than the share) or
                   False (n: exactly the share).
  W                the current _20d winner of the group, rate rules as they are: "asis", "rand" (random selection) and same_t{tol}_{m|n}.

Groups: the separable, non-separable and rotated functions and shifts of the gadapt_0611 studies.
Every run logs, per quarter of the budget, the mutated share of the offspring and the share of the offspring whose parents are "the same".
Output: one JSON line per run in out/runs.jsonl; a rerun skips the finished runs (pause = stop it, resume = the same command).
Run from the repository root: PYTHONPATH=vendor/gadapt-0.6.12:. .venv/bin/python analysis/same_parents/run.py [workers]
"""
import gc
import json
import multiprocessing as mp
import os
import sys

import numpy as np
import optuna

from gadapt.operations.mutation.population_mutation import base_candidate_solution_mutation_selector as bsel
from gadapt_hpo.benchmarks.registry import get_problem, problems_for
from gadapt_hpo.evaluation import TargetRecorder, area_gap, log_gap, run_seed
from gadapt_hpo.reporting import load_settings
from gadapt_hpo.strategies import STRATEGIES

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(HERE, "out", "runs.jsonl")
RUNS = 10
SEED_OFFSET = 9000
optuna.logging.set_verbosity(optuna.logging.WARNING)
STRATEGY = STRATEGIES["gadapt"]
NAMES = {p.name for p in STRATEGY.parameters("full7-0611")}
TOLERANCES = (0.0, 5e-9, 1e-3, 3e-2)


def study(name):
    return optuna.load_study(study_name=name, storage=f"sqlite:///results/{name}.db")


def settings_of(name):
    return load_settings(study(name))


GROUPS = {
    "separable": settings_of("gadapt-0611-separable-20d-2000-shifted-area"),
    "nonseparable": settings_of("gadapt-0611-nonseparable-20d-2000-shifted-area"),
    "rotated": settings_of("gadapt-0611-all-20d-2000-shifted-rotated-area"),
}
BASELINE = dict(STRATEGY.baseline_for("full7-0611"))
T226 = {k: v for k, v in study("gadapt-0611-all-20d-2000-shifted-rotated-area").trials[5].params.items() if k in NAMES}
BASES = {"B32": (dict(BASELINE), 16), "B128": ({**BASELINE, "population_size": 128}, 64), "T254": ({**BASELINE, **T226}, 60)}
with open(os.path.join(ROOT, "campaign_20d_2000.json")) as f:
    WINNERS = {g: next(iter(e["extras"].values())) for g, e in json.load(f)["gadapt_0611"].items()}
OFF = dict(pmr_cost_diversity=False, pmr_columnar=False, pmr_random=False, pmr_lookback=False, pmr_cost_decades=False, pmr_strict=True)


def tol_name(t):
    return f"{t:g}"


def arms(base):
    """arm -> changes of the base configuration"""
    a = {}
    if base == "W":
        a["asis"] = {}
        a["rand"] = dict(population_mutation_selection="random")
        for t in TOLERANCES:
            for m in (True, False):
                a[f"same_t{tol_name(t)}_{'m' if m else 'n'}"] = dict(population_mutation_selection="same_parents",
                                                                     same_parents_tolerance=t, must_mutate_for_same_parents=m)
        return a
    offspring = BASES[base][1]
    number = lambda s: dict(OFF, number_of_mutation_candidate_solutions=max(1, round(s * offspring)))
    for s in (10, 25, 50, 75, 100):
        a[f"rand{s}"] = dict(number(s / 100), population_mutation_selection="random")
    for s in (25, 50, 75):
        for t in TOLERANCES:
            for m in (True, False):
                a[f"same{s}_t{tol_name(t)}_{'m' if m else 'n'}"] = dict(number(s / 100), population_mutation_selection="same_parents",
                                                                        same_parents_tolerance=t, must_mutate_for_same_parents=m)
    return a


# ---- run-time instrumentation (in the worker processes) ----
STATE = {"log": None, "budget": 1}
_orig_mutate = bsel.BaseCandidateSolutionMutationSelector.mutate


def _mutate(self, population):
    self.population = population
    offspring = self._get_unallocated_candidate_solutions()
    before = len(offspring)
    same = None
    if before and not any(np.isnan(c.parent_structural_diversity_coefficient) for c in offspring):
        same = sum(self._has_same_parents(c) for c in offspring) / before
    _orig_mutate(self, population)
    after = len(self._get_unallocated_candidate_solutions())
    if before:
        STATE["log"].append((population.number_of_evaluations / STATE["budget"], (before - after) / before, same))


bsel.BaseCandidateSolutionMutationSelector.mutate = _mutate


def task(t):
    base, arm, group, pname, index, run = t
    settings = GROUPS[group]
    config = {**(WINNERS[group] if base == "W" else BASES[base][0]), **arms(base)[arm]}
    problem = get_problem(pname)
    budget = settings.budget(problem.number_of_variables)
    STATE.update(log=[], budget=budget)
    row = dict(base=base, arm=arm, group=group, problem=pname, run=run)
    try:
        cf = problem.cost_function(settings.function_transform, run % settings.instances)
        optimum = problem.optimum_of(cf)
        rec = TargetRecorder(cf, optimum)
        best = STRATEGY.run(config, rec, problem.bounds, budget, run_seed(settings, SEED_OFFSET, index, run))
        gap = area_gap(best - optimum, rec.curve, budget)
        quarter = lambda q, i: [e[i] for e in STATE["log"] if q / 4 <= min(e[0], 0.999999) < (q + 1) / 4 and e[i] is not None]
        mean = lambda v: float(np.mean(v)) if v else None
        row.update(score=log_gap(gap), gap=best - optimum,
                   share=mean([e[1] for e in STATE["log"]]), same=mean([e[2] for e in STATE["log"] if e[2] is not None]),
                   quarters=[mean(quarter(q, 1)) for q in range(4)], same_quarters=[mean(quarter(q, 2)) for q in range(4)])
    except Exception as error:
        row.update(error=f"{type(error).__name__}: {error}")
    return row


def all_tasks():
    out = []
    for group, settings in GROUPS.items():
        for index, problem in enumerate(problems_for(settings)):
            for run in range(RUNS):
                for base in (*BASES, "W"):
                    for arm in arms(base):
                        out.append((base, arm, group, problem.name, index, run))
    return out


if __name__ == "__main__":
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 14
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    done = set()
    if os.path.exists(OUT):
        for line in open(OUT):
            r = json.loads(line)
            if "error" not in r:
                done.add((r["base"], r["arm"], r["group"], r["problem"], r["run"]))
    todo = [t for t in all_tasks() if (t[0], t[1], t[2], t[3], t[5]) not in done]
    print(f"{len(todo)} runs to do ({len(done)} done)", flush=True)
    # freeze before forking, so that no worker finalizes an inherited SQLite connection of a study (see analysis/rate_rules)
    gc.collect()
    gc.freeze()
    with mp.get_context("fork").Pool(workers) as pool, open(OUT, "a") as f:
        for i, row in enumerate(pool.imap_unordered(task, todo, chunksize=1), 1):
            f.write(json.dumps(row) + "\n")
            f.flush()
            if "error" in row:
                print("error:", row, flush=True)
            if i % 1000 == 0:
                print(f"{i}/{len(todo)}", flush=True)
    print("finished", flush=True)
