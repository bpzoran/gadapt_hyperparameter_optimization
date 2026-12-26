"""
Held-out test of a GAdapt study on the rotated BBOB functions: the configurations of its validation file on BBOB instances that neither the
study nor its validation (instances 101-110) used. One run per function and instance, the same seeds for every configuration, 20 variables,
2,000 evaluations per variable. Run it when the study is validated:

    PYTHONPATH=vendor/gadapt-0.6.7:. .venv/bin/python analysis/bbob/holdout.py        (instances 1-15, bbob_rotated_20d-2000_holdout.json)
    PYTHONPATH=vendor/gadapt-0.6.9:. .venv/bin/python analysis/bbob/holdout.py as3    (201-230, bbob_rotated_as3_20d-2000_holdout.json)

It compares the winner of the validation (the best of its top trials, chosen there, not here) with the validated extras (the current _20d
configurations, the previous winner): per function the mean log10 area gap, and over the 17 functions a two-sided Wilcoxon signed-rank test
with Holm's correction. Writes the JSON to results/.
"""
import json
import multiprocessing
import os
import sys

import numpy as np
from scipy.stats import wilcoxon

from gadapt_hpo.benchmarks import bbob
from gadapt_hpo.evaluation import TargetRecorder, area_gap, log_gap, run_gadapt
from gadapt_hpo.optimizer import gadapt_version

# study, gadapt release, instances, output
TESTS = {"full6": ("gadapt-bbob-rotated-20d-2000-none-area", "0.6.7", range(1, 16), "results/bbob_rotated_20d-2000_holdout.json"),
         "as3": ("gadapt-bbob-as3-rotated-20d-2000-none-area", "0.6.9", range(201, 231), "results/bbob_rotated_as3_20d-2000_holdout.json")}
STUDY, GADAPT, INSTANCES, OUTPUT = TESTS[sys.argv[1] if len(sys.argv) > 1 else "full6"]
N, BUDGET = 20, 40000


def run(task):
    name, config, function, instance = task
    cost = bbob.BbobFunction(function, N, instance)
    recorder = TargetRecorder(cost, cost.optimum)
    best = run_gadapt(config, recorder, [bbob.BOUNDS] * N, BUDGET, 900_000_000 + 1000 * function + instance)
    return name, function, instance, area_gap(best - cost.optimum, recorder.curve, BUDGET)


def main():
    if gadapt_version() != GADAPT:
        sys.exit(f"gadapt {gadapt_version()} is on the path, the study used {GADAPT} (see the PYTHONPATH in the docstring)")
    with open(f"results/{STUDY}_validation.json") as f:
        candidates = json.load(f)["candidates"]
    winner = min((n for n in candidates if n.startswith("top")), key=lambda n: candidates[n]["score"])
    names = [winner] + [n for n in candidates if n.startswith(("current", "previous"))]
    tasks = [(n, candidates[n]["config"], f, i) for n in names for f in bbob.ROTATED for i in INSTANCES]
    gaps = {n: {f: [None] * len(INSTANCES) for f in bbob.ROTATED} for n in names}
    with multiprocessing.get_context("fork").Pool(os.cpu_count()) as pool:
        for name, function, instance, gap in pool.imap_unordered(run, tasks):
            gaps[name][function][instance - INSTANCES[0]] = gap
    score = {n: np.array([np.mean([log_gap(g, 1e-300) for g in gaps[n][f]]) for f in bbob.ROTATED]) for n in names}
    print("function " + "".join(f"{n[:30]:>32s}" for n in names))
    for k, f in enumerate(bbob.ROTATED):
        print(f"f{f:<8d}" + "".join(f"{score[n][k]:32.2f}" for n in names))
    print("mean     " + "".join(f"{score[n].mean():32.3f}" for n in names))
    others = names[1:]
    p = [float(wilcoxon(score[winner], score[n]).pvalue) for n in others]
    holm, previous = {}, 0.0
    for rank, k in enumerate(np.argsort(p)):
        previous = holm[others[k]] = max(previous, min(1.0, (len(p) - rank) * p[k]))
    for n in others:
        d = score[winner] - score[n]
        print(f"{winner} against {n}: {d.mean():+.3f}, better on {(d < 0).sum()}, worse on {(d > 0).sum()} functions, Holm p = {holm[n]:.4f}")
    with open(OUTPUT, "w") as f:
        json.dump(dict(study=STUDY, gadapt=GADAPT, instances=list(INSTANCES), budget=BUDGET, winner=winner, holm_p=holm,
                       configs={n: candidates[n]["config"] for n in names}, scores={n: float(score[n].mean()) for n in names}, gaps=gaps),
                  f, indent=1)
    print(f"saved {OUTPUT}")


if __name__ == "__main__":
    main()
