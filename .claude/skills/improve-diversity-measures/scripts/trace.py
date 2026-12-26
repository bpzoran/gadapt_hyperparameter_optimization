"""Trace the diversity measures through GAdapt runs of a tuned configuration: is a measure still informative when the rule uses it?

    <python> .claude/skills/improve-diversity-measures/scripts/trace.py STUDY TRIAL [--variant current] [--functions f ...] [--runs 3]
        [--workers 8] [--out results/trace_<name>.json]

Run from the repository root with the study's GAdapt on the path (PYTHONPATH=vendor/gadapt-X.Y.Z:.). Per generation it records the
evaluations used, the best gap and, over the population, the columnar diversity of the decision variables and the parent structural and
parent cost diversity of the candidate solutions: mean, share of exact zeros, and the share of distinct values (1 = all different; low =
most are ties, so a ranking by the measure is mostly the random tie-break). It prints these at 1, 5, 10, 25, 50 and 100% of the budget, and
the share of the budget at which the mean first falls below 0.01 ("collapse"), and how many offspring a generation has and what share of
them is mutated: when nearly all are mutated, a selection of candidate solutions (parent diversity) has no choice to make. A measure that
is NaN is not computed: no option uses it.
"""
import argparse
import json
import math
from multiprocessing import Pool

from common import finite, load, run
import measures

CHECKPOINTS = (0.01, 0.05, 0.1, 0.25, 0.5, 1.0)


def stats(values):
    v = finite(values)
    if not v:
        return None
    return {"mean": sum(v) / len(v), "zero": sum(x == 0 for x in v) / len(v), "distinct": len(set(v)) / len(v)}


def task(args):
    variant, params, settings, function, problem_index, run_index, offset = args
    measures.apply(variant)
    rows = []

    def on_generation(population):
        rows.append({"evaluations": population.number_of_evaluations,
                     "offspring": measures.STATE["offspring"], "mutated": measures.STATE["mutated"],
                     "columnar": stats([dv.columnar_diversity_coefficient for dv in population.options.decision_variables]),
                     "parent_structural": stats([c.parent_structural_diversity_coefficient for c in population]),
                     "parent_cost": stats([c.parent_cost_diversity_coefficient for c in population])})
    measures.STATE["on_generation"] = on_generation
    gap, hits, area, _ = run(params, settings, function, problem_index, run_index, offset)
    measures.STATE["on_generation"] = None
    return function, run_index, gap, area, rows


def summary(out, budget):
    by_function = {}
    for function, _, gap, area, rows in out:
        by_function.setdefault(function, []).append((gap, area, rows))
    for function, runs in by_function.items():
        ends = ", ".join(f"{rows[-1]['evaluations'] / budget:.0%}" for _, _, rows in runs)
        print(f"\n{function}: mean log10 area gap {sum(math.log10(max(a, 1e-300)) for _, a, _ in runs) / len(runs):.2f}; "
              f"the runs end at {ends} of the budget (a checkpoint after the end shows the last generation)")
        generations = [r for _, _, rows in runs for r in rows[1:] if r["offspring"]]
        if generations:
            print(f"  offspring per generation {sum(r['offspring'] for r in generations) / len(generations):.1f}, mutated "
                  f"{sum(r['mutated'] for r in generations) / sum(r['offspring'] for r in generations):.0%} of them "
                  "(near 100%: a selection of candidate solutions has nothing to choose, so its measure cannot matter)")
        for measure in ("columnar", "parent_structural", "parent_cost"):
            if all(r[measure] is None for _, _, rows in runs for r in rows):
                print(f"  {measure:18s} not computed")
                continue
            cells, collapse = [], []
            for share in CHECKPOINTS:
                picked = [next((r[measure] for r in rows if r["evaluations"] >= share * budget and r[measure]), rows[-1][measure])
                          for _, _, rows in runs]
                picked = [p for p in picked if p]
                mean = lambda k: sum(p[k] for p in picked) / len(picked)
                cells.append(f"{share:4.0%} {mean('mean'):.1e} z{mean('zero'):.0%} d{mean('distinct'):.0%}")
            for _, _, rows in runs:
                first = next((r["evaluations"] for r in rows if r[measure] and r[measure]["mean"] < 0.01), None)
                collapse.append(f"{first / budget:.0%}" if first else "never")
            print(f"  {measure:18s} " + " | ".join(cells) + f"  collapse {', '.join(collapse)}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("study"), p.add_argument("trial", type=int)
    p.add_argument("--variant", default="current", choices=list(measures.VARIANTS))
    p.add_argument("--functions", nargs="+"), p.add_argument("--runs", type=int, default=3)
    p.add_argument("--workers", type=int, default=8), p.add_argument("--offset", type=int, default=555_555)
    p.add_argument("--out")
    a = p.parse_args()
    params, settings = load(a.study, a.trial)
    functions = a.functions or settings.functions
    tasks = [(a.variant, params, settings, f, settings.functions.index(f) if f in settings.functions else i, r, a.offset)
             for i, f in enumerate(functions) for r in range(a.runs)]
    with Pool(a.workers) as pool:
        out = pool.map(task, tasks, chunksize=1)
    budget = settings.budget(20)
    print(f"{a.study} trial {a.trial}, variant {a.variant}, {a.runs} runs per function, budget {budget}")
    print("cells: share of the budget, mean of the measure, z = share of exact zeros, d = share of distinct values")
    summary(out, budget)
    if a.out:
        json.dump({"study": a.study, "trial": a.trial, "variant": a.variant, "budget": budget, "runs": out}, open(a.out, "w"))


if __name__ == "__main__":
    main()
