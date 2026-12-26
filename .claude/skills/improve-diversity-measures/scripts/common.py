"""Shared helpers of trace.py and compare.py: a tuned configuration from a study, its settings, and one recorded GAdapt run."""
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import optuna  # noqa: E402

from gadapt_hpo.benchmarks.registry import get_problem  # noqa: E402
from gadapt_hpo.evaluation import TargetRecorder, area_gap, run_seed  # noqa: E402
from gadapt_hpo.settings import Settings  # noqa: E402
from gadapt_hpo.strategies import get_strategy  # noqa: E402

optuna.logging.set_verbosity(optuna.logging.ERROR)
LEVELS = list(range(2, -9, -1))


def load(study: str, trial: int) -> tuple[dict, Settings]:
    """The parameters of a trial and the settings of its study (from the validation file, so the budget and shifts are the study's)."""
    params = dict(optuna.load_study(study_name=study, storage=f"sqlite:///results/{study}.db").trials[trial].params)
    settings = Settings.from_dict(json.load(open(f"results/{study}_validation.json"))["settings"])
    return params, settings


def run(params: dict, settings: Settings, function: str, problem_index: int, run_index: int, seed_offset: int):
    """One run on the study's shift number run_index % instances; returns (gap, evaluations to each level, area gap, optimum)."""
    problem = get_problem(f"{function}-20") if "-" not in function else get_problem(function)
    budget = settings.budget(problem.number_of_variables)
    recorder = TargetRecorder(problem.cost_function(settings.function_transform, run_index % settings.instances), problem.optimum)
    best = get_strategy("gadapt").run(params, recorder, problem.bounds, budget, run_seed(settings, seed_offset, problem_index, run_index))
    gap = best - problem.optimum
    hits = {L: next((c for c, lv in recorder.curve if lv <= L + 1e-12), None) for L in LEVELS}
    return gap, hits, area_gap(gap, recorder.curve, budget), problem.optimum


def finite(values):
    return [v for v in values if v is not None and not math.isnan(v)]
