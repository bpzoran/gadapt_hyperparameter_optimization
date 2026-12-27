"""Leave-one-out ablation of the diversity rules of a tuned GAdapt winner (the _20d configurations of gadapt_experiments).

Each variant switches one diversity rule of the winner off (its operator removed from the option, random where nothing is left), nothing
tuned again; one more switches all of them off, and one replaces adaptive_step by random mutation (a reference: adaptive_step is not a
diversity rule). Every variant runs on the same seeds and shifts (paired runs). Per run it records the final gap, the area gap and the first
evaluation at which the best gap reached each level 1e2..1e-8. Analyze with analyze_loo.py.

    PYTHONPATH=vendor/gadapt-0.6.7:. .venv/bin/python analysis/ablation/run_loo.py separable WORKERS OUT.json [RUNS]
    PYTHONPATH=vendor/gadapt-0.6.7:. .venv/bin/python analysis/ablation/run_loo.py nonseparable WORKERS OUT.json [RUNS]
    PYTHONPATH=vendor/gadapt-0.6.10:. .venv/bin/python analysis/ablation/run_loo.py rotated WORKERS OUT.json [RUNS]
    PYTHONPATH=vendor/gadapt-0.6.7:. .venv/bin/python analysis/ablation/run_loo.py nonseparable-noas|rotated-noas WORKERS OUT.json [RUNS]

Run from the repository root (it reads results/<study>.db and the study's validation settings).
"""
import json
import sys
from multiprocessing import Pool

import optuna

from gadapt_hpo.benchmarks.registry import get_problem
from gadapt_hpo.evaluation import TargetRecorder, area_gap, run_seed
from gadapt_hpo.settings import Settings
from gadapt_hpo.strategies import get_strategy

optuna.logging.set_verbosity(optuna.logging.ERROR)
R = "results/"
OFFSET = 777_777  # not used by any study, validation or earlier ablation
LEVELS = list(range(2, -9, -1))


def trial(study: str, number: int) -> dict:
    return dict(optuna.load_study(study_name=study, storage=f"sqlite:///{R}{study}.db").trials[number].params)


def cases() -> dict:
    """case -> (study, trial, {variant: changed parameters}); the diversity rules each winner uses, switched off one at a time."""
    as_off = {"dv_adaptive_step": False, "dv_random": True, "dv_columnar": False, "dv_cost_diversity": False}  # plain random mutation
    sep = {"- pmr cost diversity": {"pmr_cost_diversity": False},
           "- parent diversity selection": {"population_mutation_selection": "random"},
           "- dv cost diversity": {"dv_cost_diversity": False}}
    nonsep = {"- pmr cost diversity": {"pmr_cost_diversity": False},
              "- parent diversity selection": {"population_mutation_selection": "random"},
              "- columnar selection": {"candidate_solution_mutation_selection": "random"},
              # its columnar range is 0.3189-0.3192, so this one is expected to change little
              "- crossover columnar diversity": {"co_columnar": False, "co_fixed": False, "crossover_probability": 0.319}}
    rot = {"- pmr columnar diversity": {"pmr_columnar": False},
           "- crossover columnar diversity": {"co_columnar": False},
           "- diversity target of adaptive_step": {"as_diversity_target": False}}
    # the winners without adaptive_step (full6-noas, 2026-12-26); a rule switched off leaves random in its place
    nonsep_noas = {"- dv cost diversity": {"dv_cost_diversity": False, "dv_random": True}}
    rot_noas = {"- pmr cost diversity": {"pmr_cost_diversity": False, "pmr_random": True},
                "- parent diversity selection": {"population_mutation_selection": "random"},
                "- csr columnar diversity": {"csr_columnar": False},
                "- columnar selection": {"candidate_solution_mutation_selection": "random"},
                "- dv columnar diversity": {"dv_columnar": False},
                "- dv cost diversity": {"dv_cost_diversity": False}}
    out = {"separable": ("gadapt-dvdiv-separable-20d-2000-shifted-area", 303, sep, None),
           "nonseparable-noas": ("gadapt-noas-nonseparable-20d-2000-shifted-area", 189, nonsep_noas, None),
           "rotated-noas": ("gadapt-noas-all-20d-2000-shifted-rotated-area", 226, rot_noas, None),
           "nonseparable": ("gadapt-067-nonseparable-20d-2000-shifted-area", 78, nonsep, as_off),
           "rotated": ("gadapt-0610-all-20d-2000-shifted-rotated-area", 90, rot, {**as_off, "csm_adaptive_step": False})}
    return out


CASE = sys.argv[1]
STUDY, NUMBER, RULES, AS_OFF = cases()[CASE]
BASE = trial(STUDY, NUMBER)
CONFIGS = {"as tuned": BASE, **{k: {**BASE, **v} for k, v in RULES.items()},
           "- all diversity rules": {**BASE, **{k: v for change in RULES.values() for k, v in change.items()}}}
if AS_OFF:
    CONFIGS["- adaptive_step (reference)"] = {**BASE, **AS_OFF}
S = Settings.from_dict(json.load(open(f"{R}{STUDY}_validation.json"))["settings"])
RUNS = int(sys.argv[4]) if len(sys.argv) > 4 else 30


def task(a):
    name, p_i, fn, r = a
    pr = get_problem(f"{fn}-20")
    budget = S.budget(pr.number_of_variables)
    rec = TargetRecorder(pr.cost_function(S.function_transform, r % S.instances), pr.optimum)
    best = get_strategy("gadapt").run(CONFIGS[name], rec, pr.bounds, budget, run_seed(S, OFFSET, p_i, r))
    gap = best - pr.optimum
    hits = {L: next((c for c, lv in rec.curve if lv <= L + 1e-12), None) for L in LEVELS}
    return name, fn, r, gap, hits, area_gap(gap, rec.curve, budget)


if __name__ == "__main__":
    tasks = [(n, i, fn, r) for n in CONFIGS for i, fn in enumerate(S.functions) for r in range(RUNS)]
    with Pool(int(sys.argv[2])) as pool:
        out = pool.map(task, tasks, chunksize=1)
    json.dump({"case": CASE, "study": STUDY, "trial": NUMBER, "offset": OFFSET, "configs": CONFIGS, "budget": S.budget(20),
               "levels": LEVELS, "runs": out}, open(sys.argv[3], "w"))
    print("done", CASE, len(out))
