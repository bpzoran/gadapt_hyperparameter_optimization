"""
Does the diversity-driven target of adaptive_step with its lookback (the part of the as3 winner that its ablation found useful) improve the
current rotated `_20d` configuration? The current configuration, the same with only the two options added (the values of the winner, not
tuned), and the winner, all with GAdapt 0.6.9, 30 paired runs per function, 20 variables, 2,000 evaluations per variable, on

- the 17 rotated BBOB functions, instances 301-330 (101-110, 1-15 and 201-230 are used by the studies and the earlier tests);
- the 10 functions of gadapt_experiments, shifted and rotated, transform instances 100-129 (the studies used 0-3).

    PYTHONPATH=vendor/gadapt-0.6.9:. .venv/bin/python analysis/bbob/target_in_current.py

The comparison decided on before the run is "current + target + lookback" against "current", on each of the two sets.
Writes results/rotated_20d-2000_target_in_current.json.
"""
import json
import multiprocessing
import os
import sys

import numpy as np
from scipy.stats import wilcoxon

from gadapt_hpo.benchmarks import bbob
from gadapt_hpo.benchmarks.registry import BENCHMARKS, Problem
from gadapt_hpo.evaluation import TargetRecorder, area_gap, gadapt_options, log_gap, run_gadapt
from gadapt_hpo.optimizer import gadapt_version
from gadapt_hpo.search_space import complete, infeasibility

STUDY = "gadapt-bbob-as3-rotated-20d-2000-none-area"
OUTPUT = "results/rotated_20d-2000_target_in_current.json"
GADAPT, N, BUDGET, RUNS = "0.6.9", 20, 40000, 30
OWN = [k for k, b in BENCHMARKS.items() if b.transformable]
SETS = {"bbob": [f"f{f}" for f in bbob.ROTATED], "own": OWN}
CURRENT, ADDED, WINNER = "current", "current + target + lookback", "as3 winner"


def make(group, function, run_index):
    """The cost function, its bounds and its optimum."""
    if group == "bbob":
        cost = bbob.BbobFunction(int(function[1:]), N, 301 + run_index)
        return cost, [bbob.BOUNDS] * N, cost.optimum
    problem = Problem(BENCHMARKS[function], N)
    return problem.cost_function("shifted_rotated", 100 + run_index), problem.bounds, problem.optimum


def run(task):
    name, config, group, function, run_index, budget = task
    cost, bounds, optimum = make(group, function, run_index)
    recorder = TargetRecorder(cost, optimum)
    seed = 1_100_000_000 + 1_000_000 * list(SETS).index(group) + 1000 * SETS[group].index(function) + run_index
    best = run_gadapt(config, recorder, bounds, budget, seed)
    return name, group, function, run_index, area_gap(best - optimum, recorder.curve, budget)


def configurations():
    with open(f"results/{STUDY}_validation.json") as f:
        candidates = json.load(f)["candidates"]
    current = next(c["config"] for n, c in candidates.items() if n.startswith("current rotated_20d"))
    winner = candidates["top2 (trial 236)"]["config"]
    options = ("as_diversity_target", "adaptive_step_min_success_rate", "as_diversity_lookback", "adaptive_step_diversity_lookback")
    return {CURRENT: current, ADDED: {**current, **{o: winner[o] for o in options}}, WINNER: winner}


def compare(a, b, functions):
    """a minus b (functions x runs of log10 gaps); below 0 a is better."""
    d = a - b
    boot = np.random.default_rng(1).integers(0, RUNS, (10000, RUNS))
    low, high = np.percentile(d.mean(0)[boot].mean(1), (2.5, 97.5))
    p = [float(wilcoxon(row).pvalue) if np.any(row) else 1.0 for row in d]
    holm, previous = {}, 0.0
    for rank, k in enumerate(np.argsort(p)):
        previous = holm[functions[k]] = max(previous, min(1.0, (len(p) - rank) * p[k]))
    m = d.mean(1)
    return dict(difference=float(d.mean()), interval=[float(low), float(high)], better=int((m < 0).sum()), worse=int((m > 0).sum()),
                p_functions=float(wilcoxon(m).pvalue), per_function={f: [float(v), holm[f]] for f, v in zip(functions, m)})


def main():
    if gadapt_version() != GADAPT:
        sys.exit(f"gadapt {gadapt_version()} is on the path, the test needs {GADAPT} (see the PYTHONPATH in the docstring)")
    configs = configurations()
    reference = gadapt_options(complete(configs[CURRENT]))
    for n, c in configs.items():
        assert infeasibility(c) is None, n
    options = gadapt_options(complete(configs[ADDED]))
    changed = {k: options.get(k) for k in {*options, *reference} if options.get(k) != reference.get(k)}
    assert set(changed) == {"adaptive_step_min_success_rate", "adaptive_step_diversity_lookback"}, changed
    print("added to the current configuration:", changed, flush=True)
    check = "--check" in sys.argv
    runs, budget = (range(RUNS - 1, RUNS), 1000) if check else (range(RUNS), BUDGET)
    tasks = [(n, c, g, f, r, budget) for g, functions in SETS.items() for f in functions for r in runs for n, c in configs.items()]
    gaps = {g: {n: {f: [None] * RUNS for f in functions} for n in configs} for g, functions in SETS.items()}
    with multiprocessing.get_context("fork").Pool(os.cpu_count()) as pool:
        for name, group, function, r, gap in pool.imap_unordered(run, tasks):
            gaps[group][name][function][r] = gap
    if check:
        print(f"{len(tasks)} short runs worked"); return
    result = {}
    for g, functions in SETS.items():
        logs = {n: np.array([[log_gap(v, 1e-300) for v in gaps[g][n][f]] for f in functions]) for n in configs}
        print(f"\n== {g}: " + ", ".join(f"{n} {logs[n].mean():.3f}" for n in configs))
        for f, *row in zip(functions, *(logs[n].mean(1) for n in configs)):
            print(f"{f:28s}" + "".join(f"{v:9.2f}" for v in row))
        result[g] = dict(scores={n: float(v.mean()) for n, v in logs.items()})
        for a, b in ((ADDED, CURRENT), (WINNER, CURRENT), (ADDED, WINNER)):
            r = result[g][f"{a} - {b}"] = compare(logs[a], logs[b], functions)
            print(f"{a} minus {b}: {r['difference']:+.3f} [{r['interval'][0]:+.3f}, {r['interval'][1]:+.3f}], better {r['better']}, worse "
                  f"{r['worse']}, p over functions {r['p_functions']:.4f}; Holm < 0.05: "
                  + ", ".join(f"{f} {v:+.2f}" for f, (v, q) in r["per_function"].items() if q < 0.05))
    with open(OUTPUT, "w") as f:
        json.dump(dict(gadapt=GADAPT, budget=BUDGET, runs=RUNS, configs=configs, result=result, gaps=gaps), f, indent=1)
    print(f"saved {OUTPUT}")


if __name__ == "__main__":
    main()
