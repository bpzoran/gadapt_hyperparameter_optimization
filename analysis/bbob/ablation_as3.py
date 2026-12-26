"""
Ablation of the winner of the as3 study (GAdapt 0.6.9, three adaptive steps) on the held-out instances 201-230: the winner with one of its
options taken away at a time, on the same instances and seeds as holdout.py, whose runs of the winner are reused. Run it after the test:

    PYTHONPATH=vendor/gadapt-0.6.9:. .venv/bin/python analysis/bbob/ablation_as3.py

Only the named option changes and nothing is tuned again, so it says what the option does in this configuration, not whether a search
without it would find an equally good one. Writes results/bbob_rotated_as3_20d-2000_ablation.json.
"""
import json
import multiprocessing
import os
import sys

import numpy as np
from scipy.stats import wilcoxon

from analysis.bbob.holdout import BUDGET, TESTS, run
from gadapt_hpo.benchmarks import bbob
from gadapt_hpo.evaluation import gadapt_options, log_gap
from gadapt_hpo.optimizer import gadapt_version
from gadapt_hpo.search_space import complete, infeasibility

STUDY, GADAPT, INSTANCES, HOLDOUT = TESTS["as3"]
OUTPUT = "results/bbob_rotated_as3_20d-2000_ablation.json"
RANDOM_RATE = {"csr_adaptive_step": False, "csr_random": True}
RANDOM_SELECTION = {"candidate_solution_mutation_selection": "random"}
VARIANTS = {
    "rate: random, same maximum": RANDOM_RATE,
    "rate: always 1 variable": {**RANDOM_RATE, "percentage_of_mutation_decision_variables": 5.0},
    "selection: random only": RANDOM_SELECTION,
    # the adaptive_step selection needs the adaptive_step mutator, so both go
    "mutator and selection: random": {"dv_adaptive_step": False, "dv_random": True, **RANDOM_SELECTION},
    "no diversity target": {"as_diversity_target": False, "as_diversity_lookback": False},
    "target without lookback": {"as_diversity_lookback": False},
    "no columnar mutation rate": {"pmr_columnar": False},
}


def main():
    if gadapt_version() != GADAPT:
        sys.exit(f"gadapt {gadapt_version()} is on the path, the study used {GADAPT} (see the PYTHONPATH in the docstring)")
    with open(HOLDOUT) as f:
        holdout = json.load(f)
    winner = holdout["winner"]
    base = holdout["configs"][winner]
    configs = {n: {**base, **change} for n, change in VARIANTS.items()}
    reference = gadapt_options(complete(base))
    for n, c in configs.items():
        assert infeasibility(c) is None, (n, infeasibility(c))
        options = gadapt_options(complete(c))
        changed = {k: options.get(k) for k in {*options, *reference} if options.get(k) != reference.get(k)}
        assert changed, f"{n} changes nothing"
        print(f"{n}: {changed}", flush=True)
    if "--dry-run" in sys.argv:
        return
    tasks = [(n, c, f, i) for f in bbob.ROTATED for i in INSTANCES for n, c in configs.items()]
    gaps = {n: {f: [None] * len(INSTANCES) for f in bbob.ROTATED} for n in configs}
    with multiprocessing.get_context("fork").Pool(os.cpu_count()) as pool:
        for name, function, instance, gap in pool.imap_unordered(run, tasks):
            gaps[name][function][instance - INSTANCES[0]] = gap
    logs = lambda g: np.array([[log_gap(v, 1e-300) for v in g[f]] for f in g])  # functions x instances
    won = logs({f: holdout["gaps"][winner][str(f)] for f in bbob.ROTATED})
    boot = np.random.default_rng(1).integers(0, len(INSTANCES), (10000, len(INSTANCES)))
    names = list(configs)
    all_logs = {n: logs(gaps[n]) for n in names}
    p = [float(wilcoxon(all_logs[n].mean(1), won.mean(1)).pvalue) for n in names]
    holm, previous = {}, 0.0
    for rank, k in enumerate(np.argsort(p)):
        previous = holm[names[k]] = max(previous, min(1.0, (len(p) - rank) * p[k]))
    print(f"\nwinner {winner}: {won.mean():.3f}. Variant minus winner; above 0 = the option helps")
    summary = {}
    for n in names:
        d = all_logs[n] - won
        low, high = np.percentile(d.mean(0)[boot].mean(1), (2.5, 97.5))
        per_function = d.mean(1)
        summary[n] = dict(score=float(all_logs[n].mean()), difference=float(d.mean()), interval=[float(low), float(high)],
                          without_f6=float(np.delete(per_function, bbob.ROTATED.index(6)).mean()), holm_p=holm[n],
                          per_function={f: float(v) for f, v in zip(bbob.ROTATED, per_function)})
        print(f"{n:32s} {d.mean():+.3f} [{low:+.3f}, {high:+.3f}]  without f6 {summary[n]['without_f6']:+.3f}  f6 {per_function[bbob.ROTATED.index(6)]:+.2f}"
              f"  worse on {(per_function > 0).sum()}, better on {(per_function < 0).sum()}  Holm p {holm[n]:.4f}")
    with open(OUTPUT, "w") as f:
        json.dump(dict(study=STUDY, gadapt=GADAPT, instances=list(INSTANCES), budget=BUDGET, winner=winner, changes=VARIANTS,
                       configs=configs, summary=summary, gaps=gaps), f, indent=1)
    print(f"saved {OUTPUT}")


if __name__ == "__main__":
    main()
