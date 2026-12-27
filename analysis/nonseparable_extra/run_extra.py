"""Tuned configurations and baselines on 11 non-separable functions at 20 variables: the 5 of the campaign's non-separable group and
6 that no study was tuned on (EXTRA_BENCHMARKS: zakharov, powell, brown, salomon, happy_cat, schwefel_2_21). Shifted, 2,000
evaluations per variable, paired runs (every configuration on the same seeds and shifts), seed offset 222_222 (used by nothing else).

    PYTHONPATH=vendor/gadapt-0.6.7:. .venv/bin/python analysis/nonseparable_extra/run_extra.py OUT.json [RUNS] [WORKERS]
    .venv/bin/python analysis/ablation/analyze_loo.py OUT.json

The configurations are read from the validation files of their studies. Base of the comparison: trial 226 of the rotated study
without adaptive_step (tuned on shifted_rotated functions, here on shifted ones).
"""
import json
import sys
from multiprocessing import Pool

from gadapt_hpo.benchmarks.registry import get_problem
from gadapt_hpo.evaluation import TargetRecorder, area_gap, run_seed
from gadapt_hpo.settings import Settings
from gadapt_hpo.strategies import get_strategy

OFFSET = 222_222
CAMPAIGN = ["rosenbrock", "ackley", "griewank", "schwefel_1_2", "expanded_schaffer_f6"]
EXTRA = ["zakharov", "powell", "brown", "salomon", "happy_cat", "schwefel_2_21"]
LEVELS = list(range(2, -9, -1))


def candidate(study: str, key: str) -> dict:
    return json.load(open(f"results/{study}_validation.json"))["candidates"][key]["config"]


NS, ROT = "gadapt-noas-nonseparable-20d-2000-shifted-area", "gadapt-noas-all-20d-2000-shifted-rotated-area"
BASE = "trial 226 (rotated, diversity, no adaptive_step)"
CONFIGS = {  # name -> (strategy, configuration)
    BASE: ("gadapt", candidate(ROT, "top1 (trial 226)")),
    "trial 189 (non-separable, cost diversity, no adaptive_step)": ("gadapt", candidate(NS, "top2 (trial 189)")),
    "trial 78 (current non-separable _20d, adaptive_step)": ("gadapt", candidate(NS, "current non_separable_functions_20d (trial 78, with adaptive_step)")),
    "control 2, non-separable (div-none trial 95)": ("gadapt", candidate(NS, "control 2: no diversity, no adaptive_step (div-none trial 95)")),
    "control 2, rotated (div-none trial 97)": ("gadapt", candidate(ROT, "control 2: no diversity, no adaptive_step (div-none trial 97)")),
    "control 1, non-separable (div-none+as trial 82)": ("gadapt", candidate("gadapt-div-none-as-nonseparable-20d-2000-shifted-area", "top2 (trial 82)")),
    "GAdapt default": ("gadapt", candidate(NS, "baseline")),
    "PyGAD random (blend, trial 167)": ("pygad_random", candidate("pygad-random-nonseparable-20d-2000-shifted-blend-area", "top1 (trial 167)")),
}
SETTINGS = Settings.from_dict(json.load(open(f"results/{NS}_validation.json"))["settings"])


def task(a):
    name, function, problem_index, run_index = a
    strategy, params = CONFIGS[name]
    problem = get_problem(f"{function}-20")
    budget = SETTINGS.budget(20)
    recorder = TargetRecorder(problem.cost_function("shifted", run_index % SETTINGS.instances), problem.optimum)
    best = get_strategy(strategy).run(params, recorder, problem.bounds, budget, run_seed(SETTINGS, OFFSET, problem_index, run_index))
    gap = best - problem.optimum
    hits = {L: next((c for c, lv in recorder.curve if lv <= L + 1e-12), None) for L in LEVELS}
    return name, function, run_index, gap, hits, area_gap(gap, recorder.curve, budget)


if __name__ == "__main__":
    out_path = sys.argv[1]
    runs = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 7
    tasks = [(n, f, i, r) for n in CONFIGS for i, f in enumerate(CAMPAIGN + EXTRA) for r in range(runs)]
    with Pool(workers) as pool:
        out = pool.map(task, tasks, chunksize=1)
    json.dump({"case": "11 non-separable functions (5 of the campaign + 6 new), shifted", "base": BASE, "offset": OFFSET,
               "configs": {k: {"strategy": s, "params": c} for k, (s, c) in CONFIGS.items()}, "budget": SETTINGS.budget(20),
               "levels": LEVELS, "runs": out}, open(out_path, "w"))
    print("done", out_path)
