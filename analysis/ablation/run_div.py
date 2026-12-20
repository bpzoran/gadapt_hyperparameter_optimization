"""Ablation: does parent-diversity population mutation selection slow early convergence but help late?
Records, per run, the evaluation at which the best gap first reached each level 1e2..1e-8."""
import json, sys, math, optuna
from multiprocessing import Pool
from gadapt_hpo.settings import Settings
from gadapt_hpo.evaluation import TargetRecorder, run_seed, area_gap
from gadapt_hpo.benchmarks.registry import get_problem
from gadapt_hpo.strategies import get_strategy
optuna.logging.set_verbosity(optuna.logging.ERROR)
R = "results/"
def trial(study, n):
    return dict(optuna.load_study(study_name=study, storage=f"sqlite:///{R}{study}.db").trials[n].params)
area = "gadapt-separable-20d-2000-shifted-area"; tgt = "gadapt-separable-20d-2000-shifted-target"
A = trial(area, 196)
configs = {
    "196 as tuned (3 diversity rules)": A,
    "196 - cost diversity (population rate)": {**A, "pmr_cost_diversity": False},
    "196 - columnar diversity (variable choice)": {**A, "candidate_solution_mutation_selection": "random"},
    "196 - cost diversity (variable mutation)": {**A, "dv_cost_diversity": False},
    "196 - all diversity rules": {**A, "pmr_cost_diversity": False, "candidate_solution_mutation_selection": "random", "dv_cost_diversity": False},
}
S = Settings.from_dict({**json.load(open(R + area + "_validation.json"))["settings"], "runs_per_problem": 10})
LEVELS = list(range(2, -9, -1))
RUNS = 10; OFFSET = 888_888
def task(a):
    name, p_i, fn, r = a
    pr = get_problem(f"{fn}-20"); B_ = S.budget(pr.number_of_variables)
    rec = TargetRecorder(pr.cost_function(S.function_transform, r % S.instances), pr.optimum)
    best = get_strategy("gadapt").run(configs[name], rec, pr.bounds, B_, run_seed(S, OFFSET, p_i, r))
    hits = {}
    for L in LEVELS:
        hits[L] = next((c for c, lv in rec.curve if lv <= L + 1e-12), None)
    return name, fn, r, best - pr.optimum, hits, area_gap(best - pr.optimum, rec.curve, B_)
if __name__ == "__main__":
    tasks = [(n, i, fn, r) for n in configs for i, fn in enumerate(S.functions) for r in range(RUNS)]
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 4) as pool:
        out = pool.map(task, tasks, chunksize=1)
    json.dump({"configs": configs, "budget": S.budget(20), "levels": LEVELS, "runs": out}, open(sys.argv[2], "w"))
    print("done", len(out))
