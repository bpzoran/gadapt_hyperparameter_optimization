"""Reports of a study: the best configurations, and their validation against the baseline on seeds the optimization never saw."""
from __future__ import annotations

import json
import os
from typing import Any, Optional

import numpy as np
import optuna
from scipy.stats import wilcoxon

from gadapt_hpo.evaluation import Evaluator
from gadapt_hpo.optimizer import load_settings, strategy_library
from gadapt_hpo.search_space import complete_v5, is_full_space, is_v6_space
from gadapt_hpo.strategies import get_strategy

# the seeds of a validation are far from the ones of the trials (the seed offset of a trial is its number)
VALIDATION_SEED_OFFSET = 10 ** 6


def completed_trials(study: optuna.Study) -> list[optuna.trial.FrozenTrial]:
    return [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE and t.value is not None]


def top_configurations(study: optuna.Study, count: int) -> list[tuple[int, float, dict[str, Any]]]:
    """(trial number, score, configuration) of the best `count` distinct configurations."""
    seen, out = [], []
    strategy = get_strategy(load_settings(study).strategy)
    names = {p.name for p in strategy.parameters(search_space_of(study))}
    for trial in sorted(completed_trials(study), key=lambda t: t.value):
        config = {name: value for name, value in trial.params.items() if name in names}
        if config in seen:
            continue
        seen.append(config)
        out.append((trial.number, trial.value, config))
        if len(out) == count:
            break
    return out


def search_space_of(study: optuna.Study) -> str:
    """The name of the search space of the study, if the strategy has it (the studies of the other strategies have one space)."""
    space = study.user_attrs.get("search_space", "standard")
    return space if space in get_strategy(load_settings(study).strategy).spaces else "standard"


def format_config(config: dict[str, Any], strategy: str = "gadapt", space: str = "standard") -> str:
    """The parameters of a configuration; with the full search space only the ones that matter in it."""
    strategy = get_strategy(strategy)
    if space not in strategy.spaces:
        space = "standard"
    # complete_v5: with the options that a configuration of an earlier space (a validated extra) does not name, at their off values
    config = complete_v5(config) if is_v6_space(space) else strategy.complete(config) if is_full_space(space) else config
    baseline = strategy.baseline_for(space)
    parameters = [p for p in strategy.parameters(space) if p.active_if is None or p.active_if(config)]
    width = max(len(p.name) for p in parameters)
    lines = []
    for p in parameters:
        value = config[p.name]
        shown = f"{value:.4g}" if isinstance(value, float) else repr(value)
        mark = "" if value == baseline[p.name] else f"   (baseline: {baseline[p.name]!r})"
        lines.append(f"  {p.name:<{width}} = {shown}{mark}")
    return "\n".join(lines)


def print_report(study: optuna.Study, top: int = 5) -> None:
    trials = completed_trials(study)
    settings = load_settings(study)
    library = study.user_attrs.get("library") or dict(package="gadapt", version=study.user_attrs.get("gadapt_version"))
    print(f"Study {study.study_name} ({settings.strategy}): {len(trials)} completed trials, {library['package']} {library['version']}")
    print(f"Settings: {json.dumps(settings.to_dict())}")
    baseline = next((t for t in trials if t.number == 0), None)
    if baseline is not None:
        print(f"Baseline (trial 0) score: {baseline.value:.3f}")
    for rank, (number, score, config) in enumerate(top_configurations(study, top), start=1):
        print(f"\n#{rank}: trial {number}, score {score:.3f} (mean log10 gap over all problems; lower is better)")
        print(format_config(config, settings.strategy, search_space_of(study)))


def validate(study: optuna.Study, workers: int, top: int, runs_per_problem: int, results_dir: str, log=print,
             extra: Optional[dict[str, dict]] = None) -> dict:
    """
    Re-scores the baseline and the best `top` configurations of the study on fresh seeds with more runs per problem, and compares
    each with the baseline problem by problem. The trial scores are optimistic (the configurations were selected for them), the
    scores of the validation are not.
    """
    settings = load_settings(study)
    candidates = {"baseline": dict(get_strategy(settings.strategy).baseline)}
    for rank, (number, _, config) in enumerate(top_configurations(study, top), start=1):
        candidates[f"top{rank} (trial {number})"] = config
    for name, config in (extra or {}).items():  # other configurations to compare with, e.g. the ones tuned before
        candidates[name] = config
    evaluations = {}
    with Evaluator(settings, workers) as evaluator:
        for name, config in candidates.items():
            log(f"validating {name} ...")
            evaluations[name] = evaluator.evaluate(config, seed_offset=VALIDATION_SEED_OFFSET, runs_per_problem=runs_per_problem)
    problem_names = [p.name for p in Evaluator(settings, 1).problems]
    base = np.array([evaluations["baseline"].problems[n].mean_log_gap for n in problem_names])

    package, version = strategy_library(settings)
    print(f"\nValidation ({settings.strategy}): {runs_per_problem} fresh runs per problem, {len(problem_names)} problems, {package} {version}")
    print(f"{'configuration':<22s} {'score':>8s} {'vs baseline':>12s} {'better':>7s} {'worse':>6s} {'p (Wilcoxon)':>13s} {'failed runs':>12s}")
    summary = {}
    for name, evaluation in evaluations.items():
        values = np.array([evaluation.problems[n].mean_log_gap for n in problem_names])
        diff = values - base
        better, worse = int(np.sum(diff < -1e-9)), int(np.sum(diff > 1e-9))
        p = float("nan") if name == "baseline" or better + worse == 0 else float(wilcoxon(values, base).pvalue)
        print(f"{name:<22s} {evaluation.score:8.3f} {evaluation.score - evaluations['baseline'].score:+12.3f} {better:7d} {worse:6d} "
              f"{p:13.4f} {evaluation.failures:12d}")
        summary[name] = dict(score=evaluation.score, difference_to_baseline=evaluation.score - evaluations["baseline"].score,
                             problems_better=better, problems_worse=worse, wilcoxon_p=p, failures=evaluation.failures,
                             config=candidates[name], problems={n: s.to_dict() for n, s in evaluation.problems.items()})

    best_name = min((n for n in evaluations if n != "baseline" and n not in (extra or {})), key=lambda n: evaluations[n].score, default=None)
    if best_name is not None:
        print(f"\nPer problem, {best_name} against the baseline (mean gap f - f*, mean log10 gap):")
        if settings.scoring == "target":
            print("(fixed-target scoring: a gap below 1e-8 is 1e-8 x the fraction of the budget a run needed to reach 1e-8)")
        elif settings.scoring == "area":
            print("(area scoring: a gap below 1e-8 is 1e-8 x the area under the convergence curve, the mean fraction of the budget a run "
                  "needed to reach the targets 1e2 ... 1e-8)")
        print(f"{'problem':<40s} {'baseline gap':>13s} {'tuned gap':>13s} {'log10 change':>13s}")
        for n in problem_names:
            b, t = evaluations["baseline"].problems[n], evaluations[best_name].problems[n]
            print(f"{n:<40s} {b.mean_gap:13.3e} {t.mean_gap:13.3e} {t.mean_log_gap - b.mean_log_gap:+13.2f}")
        print(f"\nBest validated configuration ({best_name}):\n{format_config(candidates[best_name], settings.strategy, search_space_of(study))}")

    path = os.path.join(results_dir, f"{study.study_name}_validation.json")
    with open(path, "w") as f:
        json.dump(dict(settings=settings.to_dict(), runs_per_problem=runs_per_problem, library=dict(package=package, version=version),
                       candidates=summary), f, indent=1)
    print(f"\nSaved {path}")
    return summary
