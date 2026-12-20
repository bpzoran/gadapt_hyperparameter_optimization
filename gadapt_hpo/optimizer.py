"""
The optimization: an Optuna study (TPE sampler) over the ten GAdapt parameters of search_space.py. A trial scores one configuration
on ALL benchmark problems together (evaluation.py), and the study minimizes that single score. The study is stored in SQLite, so it
can be stopped (Ctrl-C) and resumed with the same command.
"""
from __future__ import annotations

import json
import os
import time
from importlib import metadata
from typing import Optional

import optuna

from gadapt_hpo.evaluation import PENALTY_LOG10, Evaluator
from gadapt_hpo.search_space import space_violation
from gadapt_hpo.strategies import get_strategy
from gadapt_hpo.settings import Settings

optuna.logging.set_verbosity(optuna.logging.WARNING)


def gadapt_version() -> str:
    return library_version("gadapt")


def library_version(package: str) -> str:
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return "unknown"


def strategy_library(settings: Settings) -> tuple[str, str]:
    """(package, installed version) of the library that runs the strategy of the settings."""
    package = {"cmaes": "cmaes", "scipy_de": "scipy", "pygad_random": "pygad", "pygad_adaptive": "pygad"}.get(settings.strategy, "gadapt")
    return package, library_version(package)


def storage_url(results_dir: str, study_name: str) -> str:
    os.makedirs(results_dir, exist_ok=True)
    return f"sqlite:///{os.path.abspath(os.path.join(results_dir, study_name + '.db'))}"


def make_sampler(seed: int, startup_trials: int) -> optuna.samplers.BaseSampler:
    try:
        return optuna.samplers.TPESampler(seed=seed, multivariate=True, n_startup_trials=startup_trials)
    except TypeError:  # a release of Optuna where the multivariate option no longer exists
        return optuna.samplers.TPESampler(seed=seed, n_startup_trials=startup_trials)


def load_settings(study: optuna.Study) -> Settings:
    return Settings.from_dict(study.user_attrs["settings"])


def open_study(results_dir: str, study_name: str, settings: Optional[Settings] = None, seed: int = 0, startup_trials: int = 30,
               create: bool = True, search_space: str = "standard", enqueue: Optional[list[dict]] = None) -> optuna.Study:
    """
    The study `study_name`. A new study stores the settings and the installed GAdapt version and starts with the baseline
    configuration; an existing one is resumed only with equal settings (the scores of trials made with other settings are not
    comparable).
    """
    url = storage_url(results_dir, study_name)
    if not create:
        return optuna.load_study(study_name=study_name, storage=url, sampler=make_sampler(seed, startup_trials))
    study = optuna.create_study(study_name=study_name, storage=url, direction="minimize", load_if_exists=True,
                                sampler=make_sampler(seed, startup_trials))
    if "settings" not in study.user_attrs:
        study.set_user_attr("settings", settings.to_dict())
        study.set_user_attr("gadapt_version", gadapt_version())
        study.set_user_attr("library", dict(zip(("package", "version"), strategy_library(settings))))
        study.set_user_attr("search_space", search_space)
        strategy = get_strategy(settings.strategy)
        study.enqueue_trial(strategy.start_configuration(strategy.baseline_for(search_space), search_space))
        for config in enqueue or []:  # configurations tried right after the baseline (a warm start of the sampler)
            study.enqueue_trial(strategy.start_configuration(config, search_space))
    else:
        stored = load_settings(study)
        if settings is not None and stored != settings:
            raise ValueError(
                f"The study {study_name} was made with other settings:\n  stored: {json.dumps(stored.to_dict())}\n"
                f"  given:  {json.dumps(settings.to_dict())}\nResume it without settings options, or use another --study-name.")
        library = study.user_attrs.get("library") or dict(package="gadapt", version=study.user_attrs.get("gadapt_version"))
        installed = library_version(library["package"])
        if library["version"] != installed:
            print(f"WARNING: the study was started with {library['package']} {library['version']}, "
                  f"{library['package']} {installed} is installed.")
    return study


def optimize(study: optuna.Study, workers: int, trials: int, timeout: Optional[float] = None, log=print) -> None:
    settings = load_settings(study)
    strategy = get_strategy(settings.strategy)
    with Evaluator(settings, workers) as evaluator:
        log(f"study {study.study_name} ({settings.strategy}): {len(evaluator.problems)} problems "
            f"({', '.join(p.name for p in evaluator.problems)}), {settings.runs_per_problem} runs each, {evaluator.workers} workers, "
            f"{strategy_library(settings)[0]} {strategy_library(settings)[1]}")

        def objective(trial: optuna.Trial) -> float:
            space = study.user_attrs.get("search_space", "standard")
            config = strategy.suggest(trial, space)
            violation = space_violation(config, space)
            if violation is not None:  # a rule of the search space (e.g. full6: a diversity mutation), not run
                trial.set_user_attr("problems", {})
                trial.set_user_attr("failures", 0)
                trial.set_user_attr("errors", [violation])
                trial.set_user_attr("seconds", 0.0)
                return PENALTY_LOG10
            evaluation = evaluator.evaluate(config, seed_offset=trial.number if settings.seeds == "per_trial" else 0)
            trial.set_user_attr("problems", {name: s.to_dict() for name, s in evaluation.problems.items()})
            trial.set_user_attr("failures", evaluation.failures)
            trial.set_user_attr("errors", evaluation.errors)
            trial.set_user_attr("seconds", evaluation.seconds)
            return evaluation.score

        def report(study: optuna.Study, trial: optuna.trial.FrozenTrial) -> None:
            best = study.best_trial
            baseline = study.trials[0].value if study.trials and study.trials[0].value is not None else float("nan")
            log(f"{time.strftime('%H:%M:%S')} trial {trial.number:4d}: score {trial.value:7.3f} "
                f"(baseline {baseline:.3f}, best {best.value:.3f} in trial {best.number}) "
                f"{trial.user_attrs.get('seconds', 0):.0f}s" + (f", {trial.user_attrs['failures']} failed runs" if trial.user_attrs.get("failures") else ""))

        study.optimize(objective, n_trials=trials, timeout=timeout, callbacks=[report], catch=())
