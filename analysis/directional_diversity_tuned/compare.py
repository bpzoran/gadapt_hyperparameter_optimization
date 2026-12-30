"""The tuned full8-0613 configurations (directional diversity always on) against the current files of gadapt_experiments, on seeds
not used before, paired.

Arms: "winner" (the best validated trial), "winner_off" (the same with directional_diversity_probability 0), "current" (the _20d file
of gadapt_experiments for the group), "current_on" (the same with the option at 0.8; the non-separable file also with population 100,
its 11 being too few; "current_large" is that population with
the option off), "defaults_on" (GAdapt defaults, population 100, probability 1: the start the documentation suggests) and, for
the non-separable group, "rotated_on" (the rotated file with 0.8). With 50 variables, both groups also have
"previous_50d": the group's file as it was tuned for 50 variables (800 evaluations per variable), before commit ffbbfe0 of
gadapt_experiments replaced it with the 20-variable configuration that "current" therefore holds; also "winner_lc_off" (the winner
without learned coordinates) and "winner_both_off" (without learned coordinates and without directional diversity).

"winner_no_diversity" is the winner with EVERY diversity rule off (see without_diversity); rules.py switches them one at a time.
With 50 variables the rotated group also has "winner_only_directional" (directional diversity as the only diversity rule) and
"winner_only_directional_lc_off" (the same without learned coordinates).
With 20 variables, "current" and "rotated_on" are the _20d files as they were before the winners replaced them.

Output: one JSON line per run in out/compare_<N>d.jsonl; a rerun skips the finished runs. The summary is printed at the end.
Run from the repository root:
    PYTHONPATH=vendor/gadapt-0.6.13:. .venv/bin/python analysis/directional_diversity_tuned/compare.py [workers] [dimensions]
GADAPT_EXPERIMENTS overrides the path of the gadapt_experiments checkout.
"""
import gc
import importlib.util
import json
import multiprocessing as mp
import os
import random
import subprocess
import sys

import gadapt_hpo  # noqa: F401  before numpy: it limits the math libraries to one thread in each worker
import numpy as np
import optuna
from scipy.stats import wilcoxon

from gadapt_hpo.benchmarks.registry import get_problem, problems_for
from gadapt_hpo.evaluation import GADAPT_TIMEOUT_SECONDS, TARGET_FLOOR, TargetRecorder, area_gap, log_gap, run_seed
from gadapt_hpo.reporting import load_settings
from gadapt_hpo.search_space import complete, gadapt_options

HERE = os.path.dirname(os.path.abspath(__file__))
EXPERIMENTS = os.environ.get("GADAPT_EXPERIMENTS", os.path.abspath(os.path.join(
    HERE, "..", "..", "..", "..", "gadapt_experiments_project", "gadapt_experiments")))
SEED_OFFSET = 9600
BEFORE_APPLY_20D = "92d74ef"  # last commit of gadapt_experiments with the _20d files that the 20-variable winners replaced
PREVIOUS_50D = "b15a192"  # last commit of gadapt_experiments with a non_separable_functions.py tuned for 50 variables
# group -> (study label, transform in the study name, runs per function)
GROUPS = {"nonseparable": ("nonseparable", "shifted", 20), "rotated": ("all", "shifted-rotated", 10)}
optuna.logging.set_verbosity(optuna.logging.WARNING)


def experiment_config(name):
    path = os.path.join(EXPERIMENTS, "research_experiments", "settings", "gadapt_configs", f"{name}.py")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return dict(module.GADAPT_PARAMETERS)


def committed_config(commit, name):
    path = f"research_experiments/settings/gadapt_configs/{name}.py"
    namespace = {}
    exec(subprocess.check_output(["git", "-C", EXPERIMENTS, "show", f"{commit}:{path}"], text=True), namespace)
    return dict(namespace["GADAPT_PARAMETERS"])


def tuned(config):
    return gadapt_options(complete(config))  # as in a validation run (evaluation.run_gadapt)


def without_diversity(config):
    """The configuration with every diversity rule switched off, random where nothing is left, nothing tuned again (as in
    analysis/ablation/run_loo.py). adaptive_step and the learned coordinates are not diversity rules and stay. An adaptive crossover
    probability becomes the fixed middle of its range."""
    c = dict(config)
    adapts = c.get("co_columnar") or c.get("co_cost_diversity")
    c.update(directional_diversity_probability=0.0, pmr_cost_diversity=False, pmr_columnar=False, population_mutation_selection="random",
             csr_columnar=False, candidate_solution_mutation_selection="random", dv_columnar=False, dv_cost_diversity=False,
             co_columnar=False, co_cost_diversity=False, as_diversity_target=False)
    if not (c.get("pmr_random") or c.get("pmr_strict")):
        c["pmr_random"] = True
    if not (c.get("csr_random") or c.get("csr_strict") or c.get("csr_adaptive_step")):
        c["csr_random"] = True
    if not (c.get("dv_random") or c.get("dv_normal_distribution") or c.get("dv_adaptive_step")):
        c["dv_random"] = True
    if adapts:
        c["crossover_probability"] = (c["crossover_min_probability"] + c["crossover_max_probability"]) / 2
    return c


def arms(group, dimensions, study):
    """arm name -> keyword arguments of gadapt's GA."""
    with open(f"results/{study}_validation.json") as f:
        candidates = json.load(f)["candidates"]
    best = min((k for k in candidates if k.startswith("top")), key=lambda k: candidates[k]["score"])
    config = candidates[best]["config"]
    suffix = "_20d" if dimensions == 20 else ""
    stem = {"nonseparable": "non_separable_functions", "rotated": "rotated_functions"}[group]
    current = committed_config(BEFORE_APPLY_20D, stem + suffix) if dimensions == 20 else experiment_config(stem)
    on = {**current, "directional_diversity_probability": 0.8}
    large = 100 if dimensions == 20 else 150
    if on["population_size"] < large:
        on["population_size"] = large
    result = {"winner": tuned(config),
              "winner_off": tuned({**config, "directional_diversity_probability": 0.0}),
              "current": current,
              "current_on": on,
              "defaults_on": dict(population_size=large, directional_diversity_probability=1.0)}
    if on["population_size"] != current["population_size"]:  # control: the larger population alone, the option off
        result["current_large"] = {**current, "population_size": on["population_size"]}
    if group == "nonseparable":
        rotated = (committed_config(BEFORE_APPLY_20D, "rotated_functions_20d") if dimensions == 20
                   else experiment_config("rotated_functions"))
        result["rotated_on"] = {**rotated, "directional_diversity_probability": 0.8}
    if dimensions == 50:
        result["previous_50d"] = committed_config(PREVIOUS_50D, stem)
        # where the winner's gain comes from: learned coordinates off, with and without directional diversity
        result["winner_lc_off"] = tuned({**config, "learned_coordinates": False})
        result["winner_both_off"] = tuned({**config, "learned_coordinates": False, "directional_diversity_probability": 0.0})
    result["winner_no_diversity"] = tuned(without_diversity(config))
    if dimensions == 50 and group == "rotated":  # directional diversity as the only diversity rule, with and without learned coords
        only = {**without_diversity(config), "directional_diversity_probability": config["directional_diversity_probability"]}
        result["winner_only_directional"] = tuned(only)
        result["winner_only_directional_lc_off"] = tuned({**only, "learned_coordinates": False})
    return result


def task(t):
    from gadapt.ga import GA
    group, arm, pname, index, run = t
    settings = SETTINGS[group]
    problem = get_problem(pname)
    budget = settings.budget(problem.number_of_variables)
    row = dict(group=group, arm=arm, problem=pname, run=run)
    try:
        cf = problem.cost_function(settings.function_transform, run % settings.instances)
        optimum = problem.optimum_of(cf)
        rec = TargetRecorder(cf, optimum)
        seed = run_seed(settings, SEED_OFFSET, index, run)
        random.seed(seed)
        np.random.seed(seed)
        ga = GA(cost_function=rec, exit_check="evaluations", max_evaluations=budget, timeout=GADAPT_TIMEOUT_SECONDS, **ARMS[group][arm])
        for low, high in problem.bounds:
            ga.add(min_value=low, max_value=high, step=None)
        results = ga.execute()
        if not results.success or "Timeout" in str(results.message) or results.number_of_evaluations > budget:
            raise RuntimeError(f"{results.message} ({results.number_of_evaluations} evaluations)")
        best = float(results.min_cost)
        row.update(score=log_gap(area_gap(best - optimum, rec.curve, budget), TARGET_FLOOR), gap=best - optimum)
    except Exception as error:
        row.update(error=f"{type(error).__name__}: {error}")
    return row


def summary(out):
    rows = [json.loads(line) for line in open(out)]
    score = {(r["group"], r["arm"], r["problem"], r["run"]): r["score"] for r in rows if "error" not in r}
    print(f"{len(rows)} runs, {sum('error' in r for r in rows)} errors; mean log10 area gap, lower is better; "
          f"difference = winner - arm (below 0: the winner is better)")
    comparisons = []
    for group in GROUPS:
        problems = sorted({k[2] for k in score if k[0] == group})
        for arm in ARMS[group]:
            if arm == "winner":
                continue
            keys = [(p, r) for (g, a, p, r) in score if g == group and a == "winner" and (group, arm, p, r) in score]
            a = np.array([score[(group, "winner", p, r)] for p, r in keys])
            b = np.array([score[(group, arm, p, r)] for p, r in keys])
            d = a - b
            boot = np.random.default_rng(0).choice(d, (10000, len(d))).mean(axis=1)
            comparisons.append(dict(group=group, arm=arm, winner=a.mean(), other=b.mean(), diff=d.mean(),
                                    low=np.quantile(boot, 0.025), high=np.quantile(boot, 0.975),
                                    better=int((d < 0).sum()), worse=int((d > 0).sum()), n=len(d),
                                    p=wilcoxon(d).pvalue if np.any(d != 0) else 1.0))
        print(f"\n{group}: mean per function")
        print(f"  {'arm':12}" + "".join(f"{p.rsplit('-', 1)[0][:10]:>11}" for p in problems) + f"{'all':>9}")
        for arm in ARMS[group]:
            means = [np.mean([s for (g, a, p, r), s in score.items() if (g, a, p) == (group, arm, pn)]) for pn in problems]
            print(f"  {arm:12}" + "".join(f"{m:11.2f}" for m in means) + f"{np.mean(means):9.3f}")
    print("\nPaired comparisons (Holm over all of them)")
    running = 0.0
    for rank, c in enumerate(sorted(comparisons, key=lambda c: c["p"])):
        running = max(running, min(1.0, (len(comparisons) - rank) * c["p"]))
        c["holm"] = running
    for c in comparisons:
        print(f"  {c['group']:12} vs {c['arm']:12} winner {c['winner']:7.3f}  arm {c['other']:7.3f}  difference {c['diff']:+.3f} "
              f"({c['low']:+.3f} to {c['high']:+.3f})  better {c['better']:3d} worse {c['worse']:3d} of {c['n']}  Holm p {c['holm']:.2g}")


if __name__ == "__main__":
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else (os.cpu_count() or 1)
    dimensions = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    out = os.path.join(HERE, "out", f"compare_{dimensions}d.jsonl")
    STUDIES = {g: f"gadapt-0613-{label}-{dimensions}d-2000-{transform}-area" for g, (label, transform, _) in GROUPS.items()}
    GROUPS = {g: v for g, v in GROUPS.items() if os.path.exists(f"results/{STUDIES[g]}_validation.json")}
    SETTINGS = {g: load_settings(optuna.load_study(study_name=STUDIES[g], storage=f"sqlite:///results/{STUDIES[g]}.db")) for g in GROUPS}
    ARMS = {g: arms(g, dimensions, STUDIES[g]) for g in GROUPS}
    done = set()
    if os.path.exists(out):
        for line in open(out):
            r = json.loads(line)
            if "error" not in r:
                done.add((r["group"], r["arm"], r["problem"], r["run"]))
    todo = [(g, arm, problem.name, index, run)
            for g, settings in SETTINGS.items() for index, problem in enumerate(problems_for(settings))
            for run in range(GROUPS[g][2]) for arm in ARMS[g]]
    todo = [t for t in todo if (t[0], t[1], t[2], t[4]) not in done]
    print(f"{len(todo)} runs to do ({len(done)} done)", flush=True)
    # freeze before forking, so that no worker finalizes an inherited SQLite connection of a study (see analysis/rate_rules)
    gc.collect()
    gc.freeze()
    with mp.get_context("fork").Pool(workers) as pool, open(out, "a") as f:
        for row in pool.imap_unordered(task, todo, chunksize=1):
            f.write(json.dumps(row) + "\n")
            f.flush()
            if "error" in row:
                print("error:", row, flush=True)
    summary(out)
