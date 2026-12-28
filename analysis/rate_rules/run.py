"""Controlled test of the population mutation rate rules of gadapt 0.6.11: how many of the offspring are mutated, nothing else changes.

Three bases with many offspring per generation (population size is a controlled factor), every base with every rule, on the same seeds:
  B32   the full7-0611 baseline: population 32, 16 offspring per generation, every elite a parent
  B128  the same with population 128: 64 offspring
  T254  trial 226 (noas, rotated; population 254, 60 offspring)
In every base the population mutation selection is "random" (which offspring are mutated does not depend on diversity) and the upper
bound (number_of_mutation_candidate_solutions) is the number of offspring, so a rate is the share of the offspring that is mutated.

Arms: constant shares (strict rate, number = share x offspring), random, cost diversity and columnar diversity against the first population,
cost decades 8 / 16, cost and columnar diversity with the lookback 5 / 20, and "stag" (NOT a GAdapt option, patched here: the share is
s / (s + 10), s = generations without improvement, so it mutates more the longer the search is stuck).

Groups: separable, non-separable, rotated (the functions and shifts of the gadapt_0611 studies) and "stagnating": BBOB f7 Step Ellipsoid,
f20 Schwefel, f21 Gallagher 101 peaks, f22 Gallagher 21 peaks, f24 Lunacek bi-Rastrigin (instances 101-110), which GAdapt does not solve
in 40 000 evaluations and on which it spends most of the budget without progress.

Every run logs the mutated share of the offspring in each quarter of the budget. Output: one JSON line per run in out/runs.jsonl; a rerun
skips the runs that are there (pause = stop the process, resume = the same command).
Run from the repository root: PYTHONPATH=vendor/gadapt-0.6.11:. .venv/bin/python analysis/rate_rules/run.py [workers]
"""
import dataclasses
import gc
import json
import math
import multiprocessing as mp
import os
import sys

import numpy as np
import optuna

from gadapt.operations.mutation.population_mutation import base_candidate_solution_mutation_selector as bsel
from gadapt.operations.mutation.population_mutation import strict_candidate_solution_mutation_rate_determinator as strict
from gadapt_hpo.benchmarks.registry import get_problem, problems_for
from gadapt_hpo.evaluation import TargetRecorder, area_gap, log_gap, run_seed
from gadapt_hpo.reporting import load_settings
from gadapt_hpo.strategies import STRATEGIES

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out", "runs.jsonl")
RUNS = 10
SEED_OFFSET = 8000
optuna.logging.set_verbosity(optuna.logging.WARNING)
STRATEGY = STRATEGIES["gadapt"]
NAMES = {p.name for p in STRATEGY.parameters("full7-0611")}


def study(name):
    return optuna.load_study(study_name=name, storage=f"sqlite:///results/{name}.db")


def settings_of(name):
    return load_settings(study(name))


ROT = settings_of("gadapt-0611-all-20d-2000-shifted-rotated-area")
GROUPS = {
    "separable": settings_of("gadapt-0611-separable-20d-2000-shifted-area"),
    "nonseparable": settings_of("gadapt-0611-nonseparable-20d-2000-shifted-area"),
    "rotated": ROT,
    "stagnating": dataclasses.replace(ROT, functions=("bbob_f7", "bbob_f20", "bbob_f21", "bbob_f22", "bbob_f24"), instances=10),
}

BASELINE = dict(STRATEGY.baseline_for("full7-0611"))
T226 = {k: v for k, v in study("gadapt-0611-all-20d-2000-shifted-rotated-area").trials[5].params.items() if k in NAMES}
BASES = {  # (configuration, offspring per generation, measured)
    "B32": (dict(BASELINE), 16),
    "B128": ({**BASELINE, "population_size": 128}, 64),
    "T254": ({**BASELINE, **T226}, 60),
}
OFF = dict(pmr_cost_diversity=False, pmr_columnar=False, pmr_random=False, pmr_strict=False, pmr_lookback=False, pmr_cost_decades=False)


def arms(offspring):
    a = {f"const{int(s * 100)}": dict(OFF, pmr_strict=True, number_of_mutation_candidate_solutions=max(1, round(s * offspring)))
         for s in (0.1, 0.25, 0.5, 0.75, 1.0)}
    a["random"] = dict(OFF, pmr_random=True)
    a["cost"] = dict(OFF, pmr_cost_diversity=True)
    a["columnar"] = dict(OFF, pmr_columnar=True)
    for d in (8, 16):
        a[f"cdec{d}"] = dict(OFF, pmr_cost_diversity=True, pmr_cost_decades=True, population_mutation_rate_cost_decades=float(d))
    for k in (5, 20):
        a[f"costlb{k}"] = dict(OFF, pmr_cost_diversity=True, pmr_lookback=True, population_mutation_rate_diversity_lookback=k)
        a[f"collb{k}"] = dict(OFF, pmr_columnar=True, pmr_lookback=True, population_mutation_rate_diversity_lookback=k)
    a["stag"] = dict(OFF, pmr_strict=True)  # patched below
    for v in a.values():
        v.setdefault("number_of_mutation_candidate_solutions", offspring)
    return a


# ---- run-time instrumentation (in the worker processes) ----
STATE = {"arm": None, "log": None, "budget": 1}
_orig_mutate = bsel.BaseCandidateSolutionMutationSelector.mutate
_orig_strict = strict.StrictCandidateSolutionMutationRateDeterminator._get_number_of_mutation_candidate_solutions


def _mutate(self, population):
    self.population = population
    before = len(self._get_unallocated_candidate_solutions())
    _orig_mutate(self, population)
    after = len(self._get_unallocated_candidate_solutions())
    if before:
        STATE["log"].append((population.number_of_evaluations / STATE["budget"], (before - after) / before))


def _strict(self):
    if STATE["arm"] == "stag":
        s = self.population.generations_without_improvement
        return round(self.max_number_of_mutation_candidate_solutions * s / (s + 10.0))
    return _orig_strict(self)


bsel.BaseCandidateSolutionMutationSelector.mutate = _mutate
strict.StrictCandidateSolutionMutationRateDeterminator._get_number_of_mutation_candidate_solutions = _strict


def task(t):
    base, arm, group, pname, index, run = t
    settings = GROUPS[group]
    config = {**BASES[base][0], **arms(BASES[base][1])[arm], "population_mutation_selection": "random"}
    problem = get_problem(pname)
    budget = settings.budget(problem.number_of_variables)
    STATE.update(arm=arm, log=[], budget=budget)
    row = dict(base=base, arm=arm, group=group, problem=pname, run=run)
    try:
        cf = problem.cost_function(settings.function_transform, run % settings.instances)
        optimum = problem.optimum_of(cf)
        rec = TargetRecorder(cf, optimum)
        best = STRATEGY.run(config, rec, problem.bounds, budget, run_seed(settings, SEED_OFFSET, index, run))
        gap = area_gap(best - optimum, rec.curve, budget)
        shares = [[s for f, s in STATE["log"] if q / 4 <= min(f, 0.999999) < (q + 1) / 4] for q in range(4)]
        row.update(score=log_gap(gap), gap=best - optimum, quarters=[float(np.mean(s)) if s else None for s in shares],
                   share=float(np.mean([s for _, s in STATE["log"]])) if STATE["log"] else None)
    except Exception as error:
        row.update(error=f"{type(error).__name__}: {error}")
    return row


def all_tasks():
    out = []
    for group, settings in GROUPS.items():
        for index, problem in enumerate(problems_for(settings)):
            for run in range(RUNS):
                for base, (_, offspring) in BASES.items():
                    for arm in arms(offspring):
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
    # as in Evaluator: freeze the objects of this process before forking, so that no worker finalizes an inherited SQLite connection of
    # a study (a worker crashed with SIGSEGV in sqlite3Close, and the pool then waited for its result for ever)
    gc.collect()
    gc.freeze()
    with mp.get_context("fork").Pool(workers) as pool, open(OUT, "a") as f:
        for i, row in enumerate(pool.imap_unordered(task, todo, chunksize=1), 1):
            f.write(json.dumps(row) + "\n")
            f.flush()
            if "error" in row:
                print("error:", row, flush=True)
            if i % 500 == 0:
                print(f"{i}/{len(todo)}", flush=True)
    print("finished", flush=True)
