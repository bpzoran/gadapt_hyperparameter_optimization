"""Paired comparison of diversity-measure variants in a tuned configuration (nothing tuned again).

    <python> .claude/skills/improve-diversity-measures/scripts/compare.py STUDY TRIAL OUT.json --variants columnar_lookback ...
        [--off '{"pmr_columnar": false}'] [--runs 30] [--workers 14] [--offset 444444]
    <python> analysis/ablation/analyze_loo.py OUT.json

Run from the repository root with the study's GAdapt on the path (PYTHONPATH=vendor/gadapt-X.Y.Z:.). Configurations: "as tuned" (the
library's measures), one per variant (the same parameters, one measure replaced), and with --off the rule switched back to random (the
parameter changes given as JSON), which says whether the rule helps at all with the current measure. Every configuration runs on the same
seeds and shifts. The output has the format of analysis/ablation/run_loo.py, so analyze_loo.py reads it: diff above 0 = worse than the
library's measure. Use a seed offset that no study, validation or earlier comparison used (record it).
"""
import argparse
import json
from multiprocessing import Pool

from common import load, run
import measures


def task(args):
    name, variant, params, settings, function, problem_index, run_index, offset = args
    gap, hits, area, _ = run(params, settings, function, problem_index, run_index, offset)
    return name, function, run_index, gap, hits, area


def main():
    p = argparse.ArgumentParser()
    p.add_argument("study"), p.add_argument("trial", type=int), p.add_argument("out")
    p.add_argument("--variants", nargs="+", required=True, choices=[v for v in measures.VARIANTS if v != "current"])
    p.add_argument("--off", help="JSON of the parameter changes that switch the rule off (random instead)")
    p.add_argument("--runs", type=int, default=30), p.add_argument("--workers", type=int, default=14)
    p.add_argument("--offset", type=int, default=444_444)
    a = p.parse_args()
    params, settings = load(a.study, a.trial)
    configs = {"as tuned": ("current", params), **{f"measure: {v}": (v, params) for v in a.variants}}
    if a.off:
        configs["rule off (random)"] = ("current", {**params, **json.loads(a.off)})
    out = []
    for name, (variant, config) in configs.items():  # one pool per variant: a patch applies to the whole process
        tasks = [(name, variant, config, settings, f, i, r, a.offset) for i, f in enumerate(settings.functions) for r in range(a.runs)]
        with Pool(a.workers, initializer=measures.apply, initargs=(variant,)) as pool:
            out += pool.map(task, tasks, chunksize=1)
        print("done", name, flush=True)
    json.dump({"case": f"{a.study} measures", "study": a.study, "trial": a.trial, "offset": a.offset,
               "configs": {k: {"measure": v, "params": c} for k, (v, c) in configs.items()}, "budget": settings.budget(20),
               "levels": list(range(2, -9, -1)), "runs": out}, open(a.out, "w"))


if __name__ == "__main__":
    main()
