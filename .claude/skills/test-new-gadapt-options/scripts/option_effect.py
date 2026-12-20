"""Did the new options help? The warm starts, the best trials and the validated candidates of a study, with the new parameters' values.

Run from the repository root (any Python of the project; it only reads the study):
  <python> .claude/skills/test-new-gadapt-options/scripts/option_effect.py results/gadapt-067-all-20d-2000-shifted-rotated-area \
      --new-params as_diversity_target,adaptive_step_min_success_rate,csm_adaptive_step [--base-param dv_adaptive_step] [--top 10]

STUDY is the study's path without .db (or its name, looked up in results/). Prints:
- the enqueued trials (the baseline and the warm starts), so a variant with an option on can be read against its base trial;
- the best completed trials, with the new parameters (a dash: not active, i.e. off) and how many of them use each;
- the validated candidates (if the _validation.json exists), with the same values.
A penalized trial (score 6, an infeasible configuration or one that breaks the space's rule) is left out of the best trials.
"""
import argparse
import json
import sys
from pathlib import Path

import optuna

PENALTY = 6.0


def show(params: dict, names: list[str]) -> str:
    def fmt(v):
        return f"{v:.3g}" if isinstance(v, float) else str(v)
    return "  ".join(f"{n}={fmt(params[n]) if n in params else '-'}" for n in names)


def uses(params: dict, name: str) -> bool:
    v = params.get(name)
    return v is not None and v is not False


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("study")
    parser.add_argument("--new-params", required=True, help="comma-separated names of the new parameters")
    parser.add_argument("--base-param", help="the parameter the new ones need (e.g. dv_adaptive_step), shown too")
    parser.add_argument("--top", type=int, default=10)
    parser.add_argument("--enqueued", type=int, default=None, help="how many first trials were enqueued (default: from the study)")
    args = parser.parse_args()
    optuna.logging.set_verbosity(optuna.logging.ERROR)
    path = Path(args.study.removesuffix(".db"))
    if not path.parent.name:
        path = Path("results") / path
    name = path.name
    study = optuna.load_study(study_name=name, storage=f"sqlite:///{path}.db")
    names = ([args.base_param] if args.base_param else []) + [n.strip() for n in args.new_params.split(",")]
    trials = study.get_trials(deepcopy=False)

    enqueued = args.enqueued
    if enqueued is None:
        enqueued = sum(1 for t in trials if t.system_attrs.get("fixed_params") is not None)
    print(f"== {name}: {len(trials)} trials, {enqueued} enqueued")
    for t in trials[:enqueued]:
        value = "  none " if t.value is None else f"{t.value:7.3f}"
        print(f"  trial {t.number:3d} {value}  {show(t.params, names)}")

    done = sorted((t for t in trials if t.value is not None and t.value < PENALTY), key=lambda t: t.value)
    best = done[:args.top]
    print(f"best {len(best)} trials:")
    for t in best:
        print(f"  trial {t.number:3d} {t.value:7.3f}  {show(t.params, names)}")
    print("  using: " + ", ".join(f"{n} {sum(uses(t.params, n) for t in best)}/{len(best)}" for n in names))

    validation = path.parent / f"{name}_validation.json"
    if validation.exists():
        print("validated (score, better/worse than the baseline):")
        for label, c in json.loads(validation.read_text())["candidates"].items():
            print(f"  {label:58s} {c['score']:7.3f}  {c['problems_better']}/{c['problems_worse']}  {show(c['config'], names)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
