"""
Comparison of variants of one configuration (an ablation): the same GAdapt runs, with the same seeds and the same shifts/rotations,
for a base configuration taken from a study and for variants of it that change some parameters. Every variant is run on each of the
requested transformations of the functions, so that the effect of a parameter can also be compared between shifted and rotated
functions. The gaps of every run are kept (they are saved), and the variants are compared per function with a Mann-Whitney test.
"""
from __future__ import annotations

import dataclasses
import json
import os
from typing import Any

import numpy as np
from scipy.stats import mannwhitneyu

from gadapt_hpo.evaluation import GAP_FLOOR, Evaluator, log_gap
from gadapt_hpo.strategies import STRATEGIES
from gadapt_hpo.optimizer import load_settings, strategy_library
from gadapt_hpo.strategies import get_strategy

ALL_PARAMETER_NAMES = {name for strategy in STRATEGIES.values() for name in strategy.all_parameter_names}

# far from the seeds of the trials (their numbers) and of the validations (10^6)
COMPARISON_SEED_OFFSET = 2 * 10 ** 6


def parse_variants(items: list[str]) -> dict[str, dict[str, Any]]:
    """['name={"parameter": value}', ...] -> {name: overrides}"""
    variants = {}
    for item in items:
        name, separator, text = item.partition("=")
        if not separator or not name.strip():
            raise ValueError(f"a variant is written name='{{\"parameter\": value}}', not {item!r}")
        overrides = json.loads(text)
        unknown = set(overrides) - set(ALL_PARAMETER_NAMES)
        if unknown:
            raise ValueError(f"variant {name!r}: unknown parameters {sorted(unknown)}")
        variants[name.strip()] = overrides
    return variants


def mann_whitney_p(a: np.ndarray, b: np.ndarray) -> float:
    if np.array_equal(a, b):
        return 1.0
    return float(mannwhitneyu(a, b, alternative="two-sided").pvalue)


def compare(study, trial_number: int, variants: dict[str, dict[str, Any]], transforms: list[str], runs: int, instances: int,
            workers: int, results_dir: str, label: str) -> dict:
    settings = load_settings(study)
    strategy = get_strategy(settings.strategy)
    trial = next(t for t in study.trials if t.number == trial_number)
    base = dict(trial.params)
    configs = {f"base (trial {trial_number})": strategy.complete(base)}
    for name, overrides in variants.items():
        configs[name] = strategy.complete({**base, **overrides})

    gaps: dict[str, dict[str, dict[str, np.ndarray]]] = {}  # transform -> configuration -> problem -> gaps of the runs
    for transform in transforms:
        local = dataclasses.replace(settings, function_transform=transform, instances=instances, runs_per_problem=runs)
        gaps[transform] = {}
        with Evaluator(local, workers) as evaluator:
            names = [p.name for p in evaluator.problems]
            for config_name, config in configs.items():
                print(f"running {config_name!r} on {transform} functions ...", flush=True)
                per_problem: dict[str, list[float]] = {n: [] for n in names}
                for problem_name, gap, error in evaluator.outcomes(config, COMPARISON_SEED_OFFSET, runs):
                    if gap is None:
                        raise RuntimeError(f"a run of {config_name!r} failed on {problem_name}: {error}")
                    per_problem[problem_name].append(max(gap, GAP_FLOOR))
                gaps[transform][config_name] = {n: np.array(v) for n, v in per_problem.items()}

    reference = next(iter(configs))
    problem_names = list(next(iter(next(iter(gaps.values())).values())))
    print(f"\nComparison '{label}': {runs} runs per function and transformation, {instances} shifts/rotations, "
          f"{strategy_library(settings)[0]} {strategy_library(settings)[1]}, mean gap f - f* (median in brackets), p = Mann-Whitney against the reference ({reference})")
    for transform in transforms:
        print(f"\n--- {transform} functions ---")
        print(f"{'configuration':<34s}" + "".join(f"{n:>34s}" for n in problem_names))
        for config_name in configs:
            cells = []
            for n in problem_names:
                g = gaps[transform][config_name][n]
                p = "" if config_name == reference else f"  p={mann_whitney_p(g, gaps[transform][reference][n]):.3f}"
                cells.append(f"{g.mean():10.3e} ({np.median(g):9.3e}){p}")
            print(f"{config_name:<34s}" + "".join(f"{c:>34s}" for c in cells))
    if len(transforms) > 1:
        first = transforms[0]
        print(f"\n--- effect of the transformation: mean log10 gap on {transforms[1:]} minus on {first} (positive = worse), p = Mann-Whitney ---")
        print(f"{'configuration':<34s}" + "".join(f"{n:>34s}" for n in problem_names))
        for config_name in configs:
            for other in transforms[1:]:
                cells = []
                for n in problem_names:
                    a, b = gaps[first][config_name][n], gaps[other][config_name][n]
                    cells.append(f"{np.mean(np.log10(b)) - np.mean(np.log10(a)):+8.2f}  p={mann_whitney_p(a, b):.3f}")
                print(f"{config_name + ' [' + other + ']':<34s}" + "".join(f"{c:>34s}" for c in cells))

    path = os.path.join(results_dir, f"comparison_{label}.json")
    with open(path, "w") as f:
        json.dump(dict(label=label, study=study.study_name, trial=trial_number, settings=settings.to_dict(), runs=runs, instances=instances,
                       transforms=transforms, library=dict(zip(("package", "version"), strategy_library(settings))), configs=configs,
                       gaps={t: {c: {n: v.tolist() for n, v in d.items()} for c, d in by_c.items()} for t, by_c in gaps.items()}),
                  f, indent=1)
    print(f"\nSaved {path}")
    return gaps
