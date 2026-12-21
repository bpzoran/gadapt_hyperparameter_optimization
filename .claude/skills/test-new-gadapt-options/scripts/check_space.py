"""Check a new GAdapt search space and its warm starts before a study, with the new gadapt release on the path.

Run from the repository root, with the vendored release first on the path (campaign.py python always uses the campaign's 0.6.4):
  macOS / Linux:  PYTHONPATH=vendor/gadapt-0.6.7:. .venv/bin/python .claude/skills/test-new-gadapt-options/scripts/check_space.py \
                      full7 gadapt_067 --previous full6
  Windows:        $env:PYTHONPATH = "vendor\\gadapt-0.6.7;."; .venv\\Scripts\\python.exe .claude\\skills\\...\\check_space.py full7 gadapt_067 --previous full6

Checks:
1. baseline_for(SPACE) has every parameter of the space (without it the validation crashes in its report, after all its runs);
2. every warm start of the campaign entry KEY keeps the space's rule, and every warm start and extra is feasible and runs a tiny GAdapt
   run (an extra, the current configuration it is compared with, may break the space's rule);
3. random configurations of the space suggest exactly their active parameters, and the feasible ones that set a parameter the previous
   space does not have run a tiny GAdapt run too (the release accepts the options as they are passed).
Exits with status 1 on the first failure.
"""
import argparse
import importlib.metadata
import json
import sys
import warnings

warnings.filterwarnings("ignore")
import optuna  # noqa: E402

import gadapt_hpo.search_space as sp  # noqa: E402
from gadapt_hpo.strategies import STRATEGIES  # noqa: E402


def tiny_run(options: dict) -> None:
    from gadapt.ga import GA
    ga = GA(cost_function=lambda args: sum(x * x for x in args), max_attempt_no=2, **options)
    for _ in range(5):
        ga.add(-5.0, 5.0)
    result = ga.execute()
    if not result.success:
        raise RuntimeError(f"GAdapt run failed: {result.messages}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("space", help="the new search space, e.g. full7")
    parser.add_argument("key", help="its entry in campaign_20d_2000.json, e.g. gadapt_067")
    parser.add_argument("--previous", help="the space it extends (to find the new parameters), e.g. full6")
    parser.add_argument("--random", type=int, default=300, help="random configurations to check (default 300)")
    args = parser.parse_args()
    print("gadapt", importlib.metadata.version("gadapt"))
    optuna.logging.set_verbosity(optuna.logging.ERROR)
    names = {p.name for p in sp.SEARCH_SPACES[args.space]}
    new = names - {p.name for p in sp.SEARCH_SPACES[args.previous]} if args.previous else set()
    print(f"space {args.space}: {len(names)} parameters" + (f", new: {', '.join(sorted(new))}" if args.previous else ""))

    missing = names - set(STRATEGIES["gadapt"].baseline_for(args.space))
    if missing:
        print(f"FAIL: baseline_for({args.space!r}) lacks {', '.join(sorted(missing))} (fix baseline_for in gadapt_hpo/strategies.py)")
        return 1
    print("baseline: has every parameter")

    entry = json.load(open("campaign_20d_2000.json"))[args.key]
    for group, e in entry.items():
        warm, extras = list(e.get("warm_starts", [])), list(e.get("extras", {}).values())
        configs = warm + extras
        for i, c in enumerate(configs):
            problem = (sp.space_violation(c, args.space) if i < len(warm) else None) or sp.infeasibility(c)
            if problem:
                print(f"FAIL: {group} {'warm start' if i < len(warm) else 'extra'} {i}: {problem}")
                return 1
            tiny_run(sp.gadapt_options(c))
        print(f"{group}: {len(configs)} warm starts and extras run")

    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=1))
    feasible = with_new = 0
    for _ in range(args.random):
        trial = study.ask()
        config = sp.suggest(trial, args.space)
        study.tell(trial, 0.0)
        completed = sp.complete_v5(config) if sp.is_v6_space(args.space) else sp.complete(config)
        active = {p.name for p in sp.active_parameters(completed, args.space)}
        if set(config) != active:
            print(f"FAIL: suggested {sorted(set(config) ^ active)} differ from the active parameters: {config}")
            return 1
        if sp.space_violation(config, args.space) or sp.infeasibility(config):
            continue
        feasible += 1
        if new & set(config):
            with_new += 1
            tiny_run(sp.gadapt_options(config))
    print(f"random: {feasible} of {args.random} feasible, {with_new} set a new parameter and ran")
    if new and with_new == 0:
        print("FAIL: no random configuration sets a new parameter (check their active_if)")
        return 1
    print("ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
