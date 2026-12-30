"""Ablation of the tuned full7-0612 configurations: the three validated trials of every group as they are and with "same_parents" removed
from population_mutation_selection (nothing left: "random"), on the same seeds. 10 runs per function.

Output: one JSON line per run in out/ablation.jsonl; a rerun skips the finished runs. The summary is printed at the end.
Run from the repository root: PYTHONPATH=vendor/gadapt-0.6.12:. .venv/bin/python analysis/same_parents/ablate.py [workers]
"""
import gc
import json
import multiprocessing as mp
import os
import sys

import numpy as np
import optuna
from scipy.stats import wilcoxon

from gadapt_hpo.benchmarks.registry import get_problem, problems_for
from gadapt_hpo.evaluation import TARGET_FLOOR, TargetRecorder, area_gap, log_gap, run_seed
from gadapt_hpo.reporting import load_settings
from gadapt_hpo.strategies import STRATEGIES

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out", "ablation.jsonl")
RUNS = 10
SEED_OFFSET = 9500
optuna.logging.set_verbosity(optuna.logging.WARNING)
STRATEGY = STRATEGIES["gadapt"]
STUDIES = {"separable": "gadapt-0612-separable-20d-2000-shifted-area",
           "nonseparable": "gadapt-0612-nonseparable-20d-2000-shifted-area",
           "rotated": "gadapt-0612-all-20d-2000-shifted-rotated-area"}
SETTINGS = {g: load_settings(optuna.load_study(study_name=s, storage=f"sqlite:///results/{s}.db")) for g, s in STUDIES.items()}
CONFIGS = {}
for g, s in STUDIES.items():
    with open(f"results/{s}_validation.json") as f:
        CONFIGS[g] = {n.split()[0]: c["config"] for n, c in json.load(f)["candidates"].items() if n.startswith("top")}


def without_same_parents(config):
    rest = [t.strip() for t in config["population_mutation_selection"].split(",") if t.strip() != "same_parents"]
    return {**config, "population_mutation_selection": ", ".join(rest) or "random"}


def task(t):
    group, top, variant, pname, index, run = t
    settings = SETTINGS[group]
    config = CONFIGS[group][top]
    if variant == "without":
        config = without_same_parents(config)
    problem = get_problem(pname)
    budget = settings.budget(problem.number_of_variables)
    row = dict(group=group, top=top, variant=variant, problem=pname, run=run)
    try:
        cf = problem.cost_function(settings.function_transform, run % settings.instances)
        optimum = problem.optimum_of(cf)
        rec = TargetRecorder(cf, optimum)
        best = STRATEGY.run(config, rec, problem.bounds, budget, run_seed(settings, SEED_OFFSET, index, run))
        row.update(score=log_gap(area_gap(best - optimum, rec.curve, budget), TARGET_FLOOR), gap=best - optimum)
    except Exception as error:
        row.update(error=f"{type(error).__name__}: {error}")
    return row


def summary():
    rows = [json.loads(line) for line in open(OUT)]
    score = {(r["group"], r["top"], r["variant"], r["problem"], r["run"]): r["score"] for r in rows if "error" not in r}
    print(f"{len(rows)} runs, {sum('error' in r for r in rows)} errors; difference = with same_parents - without (below 0: it helps)")
    for group in STUDIES:
        for top, config in CONFIGS[group].items():
            pairs = [(v, score[(group, top, "without", p, r)]) for (g, t, var, p, r), v in score.items()
                     if (g, t, var) == (group, top, "with") and (group, top, "without", p, r) in score]
            a, b = np.array(pairs).T
            d = a - b
            p = wilcoxon(d).pvalue if np.any(d != 0) else float("nan")
            print(f"  {group:12} {top}  with {a.mean():7.3f}  without {b.mean():7.3f}  difference {d.mean():+.3f}  "
                  f"better {np.sum(d < 0):3d} worse {np.sum(d > 0):3d} of {len(d)}  p={p:.3g}  ({config['population_mutation_selection']})")


if __name__ == "__main__":
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 14
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    done = set()
    if os.path.exists(OUT):
        for line in open(OUT):
            r = json.loads(line)
            if "error" not in r:
                done.add((r["group"], r["top"], r["variant"], r["problem"], r["run"]))
    todo = [(g, top, variant, problem.name, index, run)
            for g, settings in SETTINGS.items() for index, problem in enumerate(problems_for(settings))
            for run in range(RUNS) for top in CONFIGS[g] for variant in ("with", "without")]
    todo = [t for t in todo if (t[0], t[1], t[2], t[3], t[5]) not in done]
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
    summary()
