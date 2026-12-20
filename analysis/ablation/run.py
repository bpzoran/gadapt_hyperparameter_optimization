"""Ablation: does parent-diversity population mutation selection slow early convergence but help late?
Records, per run, the evaluation at which the best gap first reached each level 1e2..1e-8."""
import json, sys, math, optuna
from multiprocessing import Pool
from gadapt_hpo.settings import Settings
from gadapt_hpo.evaluation import TargetRecorder, run_seed
from gadapt_hpo.benchmarks.registry import get_problem
from gadapt_hpo.strategies import get_strategy
optuna.logging.set_verbosity(optuna.logging.ERROR)
R = "results/"
def trial(study, n):
    return dict(optuna.load_study(study_name=study, storage=f"sqlite:///{R}{study}.db").trials[n].params)
area = "gadapt-separable-20d-2000-shifted-area"; tgt = "gadapt-separable-20d-2000-shifted-target"
ts = optuna.load_study(study_name=tgt, storage=f"sqlite:///{R}{tgt}.db")
best_pd_t = sorted([t for t in ts.trials if t.value is not None and 'parent_diversity' in str(t.params.get('population_mutation_selection'))], key=lambda t: t.value)[0]
B = dict(best_pd_t.params)
A = trial(area, 196)
configs = {
    "A 196 (random)": A,
    "A 196 + parent_diversity": {**A, "population_mutation_selection": "parent_diversity, random", "parent_diversity_sampling": B.get("parent_diversity_sampling", "roulette_wheel")},
    f"B target #{best_pd_t.number} (parent_diversity)": B,
    f"B target #{best_pd_t.number} - parent_diversity": {**B, "population_mutation_selection": "random"},
    "C 126 (parent_diversity)": trial(area, 126),
}
S = Settings.from_dict({**json.load(open(R + area + "_validation.json"))["settings"], "runs_per_problem": 10})
LEVELS = list(range(2, -9, -1))
RUNS = 10; OFFSET = 777_777
def task(a):
    name, p_i, fn, r = a
    pr = get_problem(f"{fn}-20"); B_ = S.budget(pr.number_of_variables)
    rec = TargetRecorder(pr.cost_function(S.function_transform, r % S.instances), pr.optimum)
    best = get_strategy("gadapt").run(configs[name], rec, pr.bounds, B_, run_seed(S, OFFSET, p_i, r))
    hits = {}
    for L in LEVELS:
        hits[L] = next((c for c, lv in rec.curve if lv <= L + 1e-12), None)
    return name, fn, r, best - pr.optimum, hits
if __name__ == "__main__":
    tasks = [(n, i, fn, r) for n in configs for i, fn in enumerate(S.functions) for r in range(RUNS)]
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 4) as pool:
        out = pool.map(task, tasks, chunksize=1)
    json.dump({"configs": configs, "budget": S.budget(20), "levels": LEVELS, "runs": out}, open(sys.argv[2], "w"))
    print("done", len(out))
