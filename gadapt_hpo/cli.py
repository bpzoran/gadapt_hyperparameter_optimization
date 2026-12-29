"""Command line: python -m gadapt_hpo <optimize | validate | report | compare | problems | space | reference> ..."""
from __future__ import annotations

import argparse
import json
import os
import sys

from gadapt_hpo.search_space import SEARCH_SPACES
from gadapt_hpo.settings import BUDGET_MODES, FUNCTION_TRANSFORMS, MAX_DIMENSION, SCORINGS, STRATEGY_NAMES, Settings

DEFAULT_STUDY = "gadapt-diversity-mutation"
DEFAULT_RESULTS = "results"


def add_settings_arguments(parser: argparse.ArgumentParser) -> None:
    d = Settings()
    group = parser.add_argument_group("problems and budget (they define the objective; a study can be resumed only with the same ones)")
    group.add_argument("--budget-mode", choices=BUDGET_MODES, default=d.budget_mode,
                       help=f"termination of a GAdapt run (default {d.budget_mode}: B = evaluations per variable x variables)")
    group.add_argument("--evaluations-per-variable", type=int, default=d.evaluations_per_variable,
                       help=f"budget per variable in the evaluations_per_variable mode (default {d.evaluations_per_variable})")
    group.add_argument("--max-evaluations", type=int, default=d.max_evaluations,
                       help=f"budget in the fixed_evaluations mode (default {d.max_evaluations})")
    group.add_argument("--dimensions", type=int, nargs="+", default=list(d.dimensions),
                       help=f"numbers of variables of the scalable functions, at most {MAX_DIMENSION} (default {' '.join(map(str, d.dimensions))})")
    group.add_argument("--functions", nargs="+", default=None, metavar="KEY",
                       help="only these benchmark functions (default: all but the BBOB ones; see 'problems'); bbob_f1 ... bbob_f24: the "
                            "functions of COCO, which have their own instances (--function-transform does not apply)")
    group.add_argument("--function-transform", choices=FUNCTION_TRANSFORMS, default=d.function_transform,
                       help=f"transformation of the scalable functions (default {d.function_transform})")
    group.add_argument("--runs-per-problem", type=int, default=d.runs_per_problem,
                       help=f"GAdapt runs per problem for every configuration (default {d.runs_per_problem})")
    group.add_argument("--instances", type=int, default=d.instances,
                       help=f"number of different shifts/rotations the runs of a problem cycle through (default {d.instances})")
    group.add_argument("--seeds", choices=("per_trial", "fixed"), default=d.seeds,
                       help="per_trial: every trial is scored on new seeds (default); fixed: always on the same ones")
    group.add_argument("--seed", type=int, default=d.seed, help="base seed of the runs and of the sampler (default 0)")
    group.add_argument("--scoring", choices=SCORINGS, default=d.scoring,
                       help="gap (default): the log10 of the final gap, floored at 1e-8; target: fixed-target scoring, a run that reaches the "
                            "gap 1e-8 after t of its B evaluations scores log10(1e-8 x t / B), so that faster solvers score lower; area: as target, but t / B "
                            "is the normalized area under the convergence curve (log10 of the best gap so far, clipped to [1e-8, 1e2]): the "
                            "mean fraction of the budget needed to reach the targets 1e2 ... 1e-8")
    group.add_argument("--strategy", choices=STRATEGY_NAMES, default=d.strategy,
                       help="the strategy whose hyperparameters are optimized: gadapt (default; GAdapt with diversity mutation, ten "
                            "parameters), cmaes (CMA-ES: population size and sigma), scipy_de (SciPy Differential Evolution: popsize, strategy, "
                            "mutation range, recombination), pygad_random or pygad_adaptive (PyGAD with random or adaptive mutation: population, "
                            "elite, parents, parent selection, crossover, mutation probabilities)")


def settings_from(args: argparse.Namespace) -> Settings:
    return Settings(budget_mode=args.budget_mode, evaluations_per_variable=args.evaluations_per_variable,
                    max_evaluations=args.max_evaluations, dimensions=tuple(args.dimensions),
                    functions=tuple(args.functions) if args.functions else None, function_transform=args.function_transform,
                    runs_per_problem=args.runs_per_problem, instances=args.instances, seeds=args.seeds, seed=args.seed,
                    strategy=args.strategy, scoring=args.scoring)


def add_study_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--study-name", default=DEFAULT_STUDY, help=f"name of the study (default {DEFAULT_STUDY})")
    parser.add_argument("--results-dir", default=DEFAULT_RESULTS, help=f"folder of the studies (default {DEFAULT_RESULTS})")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="gadapt-hpo", description="Hyperparameter optimization of GAdapt with diversity mutation "
                                     "over all benchmark functions together.")
    commands = parser.add_subparsers(dest="command", required=True)

    p = commands.add_parser("optimize", help="start or resume the optimization")
    add_study_arguments(p)
    add_settings_arguments(p)
    p.add_argument("--trials", type=int, default=200, help="number of trials to run now (default 200)")
    p.add_argument("--workers", type=int, default=0, help="worker processes for the GAdapt runs; 0 (default) = one per CPU")
    p.add_argument("--timeout", type=float, default=None, help="stop after this many seconds")
    p.add_argument("--startup-trials", type=int, default=30, help="random trials before the sampler starts to model (default 30)")
    p.add_argument("--search-space", choices=sorted([*SEARCH_SPACES, "native"]), default="standard",
                   help="standard (default), columnar (more ways to use variable_columnar_diversity), full (every GAdapt option that can change the "
                        "result, with every operator of the option strings on or off), or full2 (full for gadapt 0.5.7: with "
                        "saturation_to_reset, and some ranges widened), or full3 (full2 for gadapt 0.5.8: with the blx crossover and its alpha), or full4 (gadapt 0.6.0: separate rate and selection parameters of the mutation), or full5 (full4 for gadapt 0.6.2: with the adaptive_step mutation of the decision variables), or full6 (full5 with at least one diversity mutation rule, adaptive_step on its own, and only the parameters that matter), or full7 (full6 for gadapt 0.6.7: with adaptive_step_min_success_rate and the adaptive_step selection of the decision variables), or full8 (full7 for gadapt 0.6.10: with learned_coordinates_probability, the arithmetic crossover and the adaptive_step rate of the decision variables), or dvdiv-pd (full6 without adaptive_step, with a diversity rule required in decision_variable_mutation and population_mutation_rate and parent_diversity in population_mutation_selection), or full6-noas (full6 without adaptive_step), or full7-pair (full7 with adaptive_step and cost_diversity both required in the mutation of the decision variables), or full7-0611 (full7 for gadapt 0.6.11: number_of_mutation_candidate_solutions instead of the percentage, and the lookback or cost decades of the population mutation rate), or full7-0612 (full7-0611 for gadapt 0.6.12: with the same_parents mutation selection, required, and same_parents_tolerance), or full8-0613 (gadapt 0.6.13: full8 and the newer options, with directional_diversity_probability always on), or as3 (gadapt 0.6.9: adaptive_step required in the rate and the selection of the decision variables and in their mutation, no diversity rule required), or a diversity space derived from full6 (div-none, div-only-RULE, div-all; the suffix +as also tunes adaptive_step), or native (PyGAD: only the crossovers of PyGAD itself); chosen when the study is created")
    p.add_argument("--enqueue", action="append", default=[], metavar="JSON",
                   help="a configuration (JSON, the parameters it changes from the baseline) that the new study tries right after the "
                        "baseline; repeatable. Only when the study is created")

    p = commands.add_parser("validate", help="re-score the baseline and the best configurations on fresh seeds")
    add_study_arguments(p)
    p.add_argument("--top", type=int, default=3, help="number of best configurations to validate (default 3)")
    p.add_argument("--extra", action="append", default=[], metavar="NAME=JSON",
                   help="another configuration to validate with the others, e.g. one tuned before; repeatable")
    p.add_argument("--validation-runs", type=int, default=10, help="runs per problem (default 10)")
    p.add_argument("--workers", type=int, default=0, help="worker processes; 0 (default) = one per CPU")

    p = commands.add_parser("compare", help="run a configuration of a study and variants of it (an ablation) on the same seeds, "
                                           "on shifted and rotated functions")
    add_study_arguments(p)
    p.add_argument("--trial", type=int, required=True, help="the trial whose configuration is the reference")
    p.add_argument("--variant", action="append", default=[], metavar="NAME={JSON}",
                   help="a variant: its name and the parameters it changes, e.g. --variant 'no columnar={\"candidate_solution_mutation\": \"random\"}'")
    p.add_argument("--transforms", nargs="+", choices=FUNCTION_TRANSFORMS, default=["shifted", "shifted_rotated"])
    p.add_argument("--runs", type=int, default=50, help="runs per function and transformation (default 50)")
    p.add_argument("--instances", type=int, default=10, help="different shifts/rotations the runs cycle through (default 10)")
    p.add_argument("--label", default="comparison")
    p.add_argument("--workers", type=int, default=0, help="worker processes; 0 (default) = one per CPU")

    p = commands.add_parser("report", help="print the best configurations of a study")
    add_study_arguments(p)
    p.add_argument("--top", type=int, default=5)

    p = commands.add_parser("problems", help="list the benchmark problems and the budget of each")
    add_settings_arguments(p)

    p = commands.add_parser("space", help="list the parameters that are optimized and their ranges")
    p.add_argument("--search-space", choices=sorted([*SEARCH_SPACES, "native"]), default="standard")
    p.add_argument("--strategy", choices=STRATEGY_NAMES, default="gadapt")

    p = commands.add_parser("reference", help="compute the reference optima of the trigonometric functions (takes a few minutes)")
    p.add_argument("--restarts", type=int, default=12)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.command == "space":
        from gadapt_hpo.search_space import FIXED_OPTIONS, is_full_space
        from gadapt_hpo.strategies import get_strategy
        strategy = get_strategy(args.strategy)
        print(f"Optimized parameters of {args.strategy} (baseline value in brackets):")
        space = args.search_space if args.search_space in get_strategy(args.strategy).spaces else "standard"
        baseline = strategy.baseline_for(space)
        for p in strategy.parameters(space):
            print(f"  {p.name} [{baseline[p.name]!r}]: {p.describe()}" + ("   (only when it matters)" if p.active_if else ""))
        if args.strategy == "gadapt":
            print("\nFixed options:")
            fixed = dict(ensure_unique_individuals=False, logging=False) if is_full_space(space) else FIXED_OPTIONS
            for name, value in fixed.items():
                print(f"  {name} = {value!r}")
        return 0

    if args.command == "reference":
        from gadapt_hpo.benchmarks.reference import write_reference_optima
        write_reference_optima(args.restarts)
        return 0

    if args.command == "problems":
        from gadapt_hpo.benchmarks.registry import problems_for
        settings = settings_from(args)
        print(f"{'problem':<42s} {'variables':>9s} {'budget':>9s} {'f*':>14s}")
        for problem in problems_for(settings):
            optimum = "per instance" if problem.benchmark.bbob_function is not None else f"{problem.optimum:.6g}"
            print(f"{problem.name:<42s} {problem.number_of_variables:9d} {settings.budget(problem.number_of_variables):9d} {optimum:>14s}")
        return 0

    from gadapt_hpo import optimizer, reporting

    if args.command == "optimize":
        settings = settings_from(args)
        study = optimizer.open_study(args.results_dir, args.study_name, settings, seed=args.seed, startup_trials=args.startup_trials,
                                     search_space=args.search_space, enqueue=[json.loads(c) for c in args.enqueue])
        optimizer.optimize(study, args.workers, args.trials, args.timeout)
        reporting.print_report(study, top=1)
        return 0

    study = optimizer.open_study(args.results_dir, args.study_name, create=False)
    if args.command == "report":
        reporting.print_report(study, args.top)
    elif args.command == "compare":
        from gadapt_hpo import comparison
        comparison.compare(study, args.trial, comparison.parse_variants(args.variant), args.transforms, args.runs, args.instances,
                           args.workers, args.results_dir, args.label)
    elif args.command == "validate":
        extra = {}
        for item in args.extra:
            name, separator, text = item.partition("=")
            if not separator or not name.strip():
                raise ValueError(f"--extra is written NAME='{{\"parameter\": value}}', not {item!r}")
            extra[name.strip()] = json.loads(text)
        reporting.validate(study, args.workers, args.top, args.validation_runs, args.results_dir, extra=extra)
    return 0


if __name__ == "__main__":
    sys.exit(main())
