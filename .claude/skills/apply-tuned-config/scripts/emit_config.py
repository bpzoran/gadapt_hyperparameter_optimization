"""Print a validated configuration as the PARAMETERS dict of a gadapt_experiments configuration file.

Run from the HPO repository root, with the campaign's environment (the vendored gadapt on the path):
  python campaign.py python .claude/skills/apply-tuned-config/scripts/emit_config.py VALIDATION_JSON [LABEL]
LABEL is a candidate label of the file ("top2 (trial 196)") or a trial number ("196"); default: the best of top1-top3 (the new
results; the baseline and the extras, such as the current _20d file, are never chosen by default). The strategy is taken from the
file name (gadapt-, pygad-random-, pygad-adaptive-, cmaes-, scipy-de-). Floats get 4 significant digits, as in the existing files.
"""
import json
import os
import re
import sys

from gadapt_hpo import search_space
from gadapt_hpo.strategies import get_strategy

# the order of the options in the GAdapt files of gadapt_experiments (every option is written, so that the file says what GAdapt does)
GADAPT_ORDER = [
    "population_size", "keep_elitism_percentage", "number_of_crossover_parents", "percentage_of_mutation_candidate_solutions",
    "percentage_of_mutation_decision_variables", "population_mutation_rate", "population_mutation_selection",
    "candidate_solution_mutation_rate", "candidate_solution_mutation_selection", "decision_variable_mutation",
    "adaptive_step_random_probability", "parent_selection", "parent_pool", "parent_diversity_mutation_candidate_solution_sampling",
    "must_mutate_for_same_parents", "variable_columnar_diversity_mutation_decision_variable_sampling",
    "normal_distribution_mutation_min_std_dev", "normal_distribution_mutation_max_std_dev",
    "normal_distribution_mutation_min_std_dev_decay_generations", "mutation_focus_generations", "mutation_focus_exploration_probability",
    "crossover", "crossover_blx_alpha", "crossover_probability_method", "crossover_probability", "crossover_min_probability",
    "crossover_max_probability", "saturation_to_reset", "immigration_number", "ensure_unique_individuals"]
PREFIXES = [("pygad-random-", "pygad_random", "PYGAD_PARAMETERS"), ("pygad-adaptive-", "pygad_adaptive", "PYGAD_PARAMETERS"),
            ("scipy-de-", "scipy_de", "SCIPY_DE_PARAMETERS"), ("cmaes-", "cmaes", "CMAES_PARAMETERS"), ("gadapt-", "gadapt", "GADAPT_PARAMETERS")]


def short(v):
    return float(f"{v:.4g}") if isinstance(v, float) else v


def main():
    path = sys.argv[1]
    name = os.path.basename(path)
    strategy, variable = next((s, v) for p, s, v in PREFIXES if name.startswith(p))
    candidates = json.load(open(path))["candidates"]
    if len(sys.argv) > 2:
        want = sys.argv[2]
        matches = [k for k in candidates if k == want or re.search(rf"\btrial {re.escape(want)}\b", k)]
        if not matches:
            sys.exit(f"no candidate {want!r}; the candidates are: {', '.join(candidates)}")
        label = matches[0]
    else:
        label = min((k for k in candidates if k.startswith("top")), key=lambda k: candidates[k]["score"])
    config = candidates[label]["config"]
    if strategy == "gadapt":
        options = search_space.gadapt_options(search_space.complete(config))
        options.pop("logging", None)
        options.setdefault("saturation_to_reset", None)
        options.setdefault("parent_pool", "survivors")
        if options.get("crossover") != "blx":
            options.pop("crossover_blx_alpha", None)
        if not str(options.get("decision_variable_mutation", "")).startswith("adaptive_step"):
            options.pop("adaptive_step_random_probability", None)
        extra = sorted(set(options) - set(GADAPT_ORDER))
        keys = [k for k in GADAPT_ORDER if k in options] + extra
    else:
        options = get_strategy(strategy).complete(config)
        if strategy.startswith("pygad_"):  # write only the parameters that matter, as the existing files do
            if options["parent_selection"] != "tournament":
                options.pop("k_tournament", None)
            options.pop("crossover_probability" if options["crossover_type"] == "blend" else "blend_alpha", None)
        keys = list(options)
    print(f"# {name}: {label}, validated score {candidates[label]['score']:.3f}")
    print(f"{variable} = dict(")
    for k in keys:
        print(f"    {k}={short(options[k])!r},")
    print(")")


if __name__ == "__main__":
    main()
