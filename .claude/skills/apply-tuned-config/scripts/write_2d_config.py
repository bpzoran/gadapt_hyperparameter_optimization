"""Write a gadapt_experiments `<group>_2d.py` configuration file from a validated 2-variable study (the 2-variable campaign).

Run from the HPO repository root with the campaign's environment:
  python campaign.py python .claude/skills/apply-tuned-config/scripts/write_2d_config.py SPEC_JSON
SPEC_JSON is a list of entries {"algorithm", "group", "study", "winner" (candidate label), "reading" (the honest reading, one or more
paragraphs separated by blank lines), "features" (the configuration in words), optional "rules" (GAdapt: its diversity rules in words)
and "labels" (candidate label -> how the docstring names it, where the default naming would be wrong)}.
The first paragraph is taken from the algorithm's `<group>_20d.py` with the numbers of variables and evaluations changed; the parameters
come from emit_config.py; the validation numbers and the table from the validation file. Every number in the docstring comes from the
validation file; the narrative fields are written by hand, after reading the results.
"""
import json
import re
import subprocess
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
EXPERIMENTS = ROOT.parent.parent / "gadapt_experiments_project" / "gadapt_experiments" / "research_experiments" / "settings"
FILES = {"separable": "separable_functions", "nonseparable": "non_separable_functions", "rotated": "rotated_functions"}
NAMES = {"sphere": "Sphere", "rastrigin": "Rastrigin", "styblinski_tang": "Styblinski-Tang", "high_conditioned_elliptic":
         "High-Conditioned Elliptic", "levy": "Levy", "rosenbrock": "Rosenbrock", "ackley": "Ackley", "griewank": "Griewank",
         "schwefel_1_2": "Schwefel 1.2", "expanded_schaffer_f6": "Expanded Schaffer F6"}
TUNED = {"gadapt": "--search-space full6-noas, gadapt 0.6.7: the full6 space of the 20-variable campaign (only configurations that use AT "
                   "LEAST ONE DIVERSITY MUTATION RULE, the rules of the GAdapt README, no parameter that does not change the run) "
                   "without adaptive_step",
         "cmaes": "cmaes 0.13.1, IPOP restarts as in cmaes_experiment.py; only population_size and sigma_fraction were tuned",
         "scipy_de": "scipy 1.17.1; popsize, strategy, the mutation range and recombination were tuned",
         "pygad_random": "pygad 3.5.0; the population, the elite, the mating pool, the parent selection, the crossover type and its "
                         "parameters, and the mutation probability were tuned",
         "pygad_adaptive": "pygad 3.5.0; the population, the elite, the mating pool, the parent selection, the crossover type and its "
                           "parameters, and the two mutation probabilities were tuned"}
BASELINE = {"gadapt": "GAdapt with a population of 64 and the default operators",
            "cmaes": "the common settings (population 64, sigma 0.3)",
            "scipy_de": "the baseline of the search (best1exp, mutation (0.5, 1), recombination 0.7, popsize 1)",
            "pygad_random": "the common settings (population 64, the best 50 % kept and mating, roulette wheel selection, blending "
                            "crossover (alpha 0.5), mutation probability 0.1)",
            "pygad_adaptive": "the common settings (population 64, the best 50 % kept and mating, roulette wheel selection, blending "
                              "crossover (alpha 0.5), mutation probabilities 0.6 and 0.1)"}
LIBRARY = {"cmaes": "the defaults of the cmaes package as chosen at 20 variables (population 12, sigma 0.3; at 2 variables the package "
                    "would choose 6)",
           "scipy_de": "the defaults of SciPy (best1bin, popsize 15)"}
VARIABLE = {"gadapt": "GADAPT_PARAMETERS", "cmaes": "CMAES_PARAMETERS", "scipy_de": "SCIPY_DE_PARAMETERS",
            "pygad_random": "PYGAD_PARAMETERS", "pygad_adaptive": "PYGAD_PARAMETERS"}
POPULATION = {"gadapt": "GAdapt", "cmaes": "CMA-ES", "scipy_de": "DE", "pygad_random": "PyGAD", "pygad_adaptive": "PyGAD"}


def wrap(text: str) -> str:
    return "\n\n".join("\n".join(textwrap.wrap(p.replace("\n", " "), 139, break_on_hyphens=False)) for p in text.split("\n\n"))


def first_paragraph(algorithm: str, group: str) -> str:
    text = (EXPERIMENTS / f"{algorithm}_configs" / f"{FILES[group]}_20d.py").read_text()
    para = text.split('"""')[1].strip().split("\n\n")[0]
    para = " ".join(para.split())
    for old, new in (("20 VARIABLES", "2 VARIABLES"), ("40,000 evaluations", "4,000 evaluations"), ("with 20 variables", "with 2 variables")):
        assert old in para, (algorithm, group, old)
        para = para.replace(old, new)
    return para


def label_of(key: str, group: str) -> str:
    if key.startswith("current"):
        return "20-var", f"the 20-variable configuration {FILES[group]}_20d (trial {re.search(r'trial (\d+)', key).group(1)})"
    if "auto for 2 variables" in key:
        name = key.split(" (")[0]
        return "auto 2-var", f"what auto chose for 2 variables before ({FILES[group] if name == 'experiments config' else name})"
    if key.startswith("library default"):
        return "library", None
    if key.startswith("50-D"):
        return "50-var", "the configuration tuned for 50 variables"
    return key[:12], key


def parameters(validation: Path, trial: str) -> str:
    out = subprocess.run([sys.executable, str(Path(__file__).with_name("emit_config.py")), str(validation), trial],
                         capture_output=True, text=True, check=True).stdout
    return "\n".join(out.strip().split("\n")[1:])  # without the comment line


def p_text(p: float) -> str:
    return f"{p:.2g}" if p >= 0.01 else f"{p:.1e}"


def write(entry: dict) -> Path:
    alg, group, study, winner = entry["algorithm"], entry["group"], entry["study"], entry["winner"]
    validation = ROOT / "results" / f"{study}_validation.json"
    data = json.load(open(validation))
    cands = data["candidates"]
    w = cands[winner]
    trial = re.search(r"trial (\d+)", winner).group(1)
    tops = sorted(v["score"] for k, v in cands.items() if k.startswith("top"))
    problems = list(w["problems"])
    n = len(problems)
    db = __import__("optuna").load_study(study_name=study, storage=f"sqlite:///{ROOT}/results/{study}.db")
    complete = [t for t in db.trials if t.state.name == "COMPLETE"]
    startup = {"gadapt": 40, "cmaes": 20, "scipy_de": 30, "pygad_random": 30, "pygad_adaptive": 30}[alg]
    runs = data["settings"]["runs_per_problem"]

    how = (f"HOW IT WAS FOUND. A search of {len(complete)} trials (study {study} of gadapt_hyperparameter_optimization, {startup} random "
           f"start trials, {TUNED[alg]}), with {runs} runs per function and trial, started from the best configurations validated with "
           f"20 variables (2,000 evaluations per variable) and from the configuration auto chose for 2 variables before. The score was the "
           f"AREA score: a run that reaches a gap of 1e-8 counts as a gap of 1e-8 x A, where A (0 to 1) is the area under its "
           f"convergence curve (the log10 of the best gap so far, clipped to [1e-8, 1e2], over the budget, normalized), so of two runs "
           f"that both get there the faster one scores lower; a run that does not reach 1e-8 keeps its final gap. This is trial {trial}, "
           f"the best of the three configurations validated ({tops[-1]:.2f} to {tops[0]:.2f}).")
    others, columns = [], [("baseline", "baseline", cands["baseline"])]
    for k, v in cands.items():
        if k.startswith("top") or k == "baseline":
            continue
        short, text = label_of(k, group)
        text = entry.get("labels", {}).get(k, text)
        others.append(f"{v['score']:.2f} for {text or LIBRARY[alg]}")
        columns.append((short, k, v))
    columns.append(("this", winner, w))
    solved = all(w["problems"][p]["median_gap"] < 1e-8 for p in problems)
    val = (f"VALIDATION on fresh seeds, {data['runs_per_problem']} runs per function, the mean log10 of the (area) gap: {w['score']:.2f} "
           f"for this configuration, " + ", ".join(others) + f" and {cands['baseline']['score']:.2f} for {BASELINE[alg]}; better than "
           f"the baseline on {"all " + str(n) if w['problems_better'] == n else str(w['problems_better']) + " of the " + str(n)} functions (Wilcoxon p = {p_text(w['wilcoxon_p'])}). "
           + ("The median gap of this configuration is below 1e-8 on every function. " if solved else "")
           + "Mean log10 gap per function:")
    width = max(len(NAMES[p.split('-')[0]]) for p in problems) + 4
    head = "    " + "function".ljust(width) + "".join(c[0].ljust(13) for c in columns)
    rows = []
    for p in problems:
        cells = "".join(f"{c[2]['problems'][p]['mean_log_gap']:+.2f}".ljust(13) for c in columns)
        note = "" if w["problems"][p]["median_gap"] < 1e-8 else f"   (median gap {w['problems'][p]['median_gap']:.0e}: not solved in most runs)"
        rows.append("    " + NAMES[p.split("-")[0]].ljust(width) + cells.rstrip() + note)
    table = "\n".join([head.rstrip()] + rows)
    parts = [wrap(first_paragraph(alg, group))]
    if alg == "gadapt":
        parts.append(wrap("Validated with gadapt 0.6.7. It uses none of the options that 0.6.7 and 0.6.8 added, so it runs the same with "
                          "0.6.8 (requirements.txt): with them off, 0.6.8 gives the same seeded runs as 0.6.7."))
    parts.append(wrap(how))
    if entry.get("rules"):
        parts.append(wrap(entry["rules"]))
    parts += [wrap(val), table, wrap(entry["reading"]), wrap(entry["features"])]
    config = parameters(validation, trial)
    population = re.search(r"(population_size|popsize)=(\d+)", config)
    tail = f"Not validated for other numbers of variables, other budgets{'' if group == 'rotated' else ' or rotated functions'}."
    if alg == "scipy_de":
        tail += " popsize is a multiplier of the number of variables."
    if population and population.group(1) == "population_size" and population.group(2) != "64":
        tail += (f" The population differs from the common one (--population_size, 64), so {POPULATION[alg]} does not share its "
                 f"population size with the other strategies.")
    parts.append(wrap(tail))
    body = '"""\n' + "\n\n".join(parts) + '\n"""\n\n'
    if alg == "gadapt":
        use = re.search(r"USE_CASES = \[[^\]]*\]", (EXPERIMENTS / "gadapt_configs" / f"{FILES[group]}_20d.py").read_text())
        body += ("# The functions this configuration is meant for (use cases). They run when neither the run file (USE_CASES) nor the "
                 "command line\n# (--usecase) says which functions to run; those override this list.\n" + use.group(0) + "\n\n")
    body += config.replace("'", '"') + "\n"
    path = EXPERIMENTS / f"{alg}_configs" / f"{FILES[group]}_2d.py"
    path.write_text(body)
    return path


if __name__ == "__main__":
    for e in json.load(open(sys.argv[1])):
        print(write(e))
