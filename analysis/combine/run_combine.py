"""Paired screen of adaptive_step combined with cost diversity in the decision-variable mutation (non-separable, 20 variables).

    PYTHONPATH=vendor/gadapt-0.6.7:. .venv/bin/python analysis/combine/run_combine.py OUT.json [RUNS] [WORKERS]
    .venv/bin/python analysis/ablation/analyze_loo.py OUT.json

GAdapt's composed decision-variable mutator picks one of its mutators at random for every mutated variable, so
"cost_diversity, adaptive_step" uses each about half the time. Base ("as tuned"): the winner without adaptive_step
(noas trial 189, cost diversity only). Seed offset 333_333, used by nothing else.
"""
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(".claude/skills/improve-diversity-measures/scripts").resolve()))
from common import load, run  # noqa: E402

OFFSET = 333_333
COST = "gadapt-noas-nonseparable-20d-2000-shifted-area", 189
AS = "gadapt-067-nonseparable-20d-2000-shifted-area", 78


def configs():
    c, settings = load(*COST)
    a, _ = load(*AS)
    std = {k: c[k] for k in c if k.startswith("normal_distribution_mutation_min")}
    return {
        "as tuned": c,  # 189: cost diversity only
        "189 + adaptive_step": {**c, "dv_adaptive_step": True,
                                "adaptive_step_random_probability": a["adaptive_step_random_probability"]},
        "trial 78 (adaptive_step only)": a,
        "78 + cost diversity": {**a, "dv_cost_diversity": True, **std},
    }, settings


def task(args):
    name, params, settings, function, i, r = args
    gap, hits, area, _ = run(params, settings, function, i, r, OFFSET)
    return name, function, r, gap, hits, area


if __name__ == "__main__":
    out_path = sys.argv[1]
    runs = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 7
    cfgs, settings = configs()
    tasks = [(n, p, settings, f, i, r) for n, p in cfgs.items() for i, f in enumerate(settings.functions) for r in range(runs)]
    with Pool(workers) as pool:
        out = pool.map(task, tasks, chunksize=1)
    import json
    json.dump({"case": "nonseparable: adaptive_step + cost diversity", "study": COST[0], "trial": COST[1], "offset": OFFSET,
               "configs": {k: {"params": v} for k, v in cfgs.items()}, "budget": settings.budget(20),
               "levels": list(range(2, -9, -1)), "runs": out}, open(out_path, "w"))
    print("done", out_path)
