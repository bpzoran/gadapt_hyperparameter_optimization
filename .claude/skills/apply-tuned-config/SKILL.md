---
name: apply-tuned-config
description: Apply the validated winners of a finished tuning study to the gadapt_experiments project - rewrite its `*_functions_20d.py` configuration files (separable, non-separable, rotated) for GAdapt, PyGAD random/adaptive, CMA-ES or SciPy DE, with the docstring, README, run-file comments, a smoke run and a commit. Use it whenever an algorithm's studies have finished and the user wants the results in gadapt_experiments ("apply the results", "replace the _20d files", "update the configs", "commit the tuned configuration"), or when a tuning step is done and the campaign rule says to apply, commit and push before the next algorithm.
---

# Applying tuned configurations to gadapt_experiments

`gadapt_experiments` (a separate git repository; on the first computer it is `../../gadapt_experiments_project/gadapt_experiments`
relative to this repository - ask the user where it is if it is not there) runs the five algorithms on the benchmark functions. Each
algorithm has a configuration package in `research_experiments/settings/`:

| Algorithm | Package | Variable in the file |
|---|---|---|
| GAdapt (diversity mutation) | `gadapt_configs` | `GADAPT_PARAMETERS` (+ `USE_CASES`) |
| PyGAD random / adaptive | `pygad_random_configs`, `pygad_adaptive_configs` | `PYGAD_PARAMETERS` |
| CMA-ES | `cmaes_configs` | `CMAES_PARAMETERS` |
| SciPy DE | `scipy_de_configs` | `SCIPY_DE_PARAMETERS` |

Files: `separable_functions_20d.py`, `non_separable_functions_20d.py`, `rotated_functions_20d.py`. With 20 variables, `auto` picks
`<name>_20d` over `<name>` (config_selection), so writing the file is enough for it to be used.

## 1. Choose the winner of each group

```bash
<python> .claude/skills/hpo-campaign/scripts/validation_summary.py "results/<strategy>-*-20d-2000-*-area_validation.json" --best
<python> .claude/skills/hpo-campaign/scripts/validation_summary.py results/<study>_validation.json
```

The rule agreed with the user: the winner is the best **new** candidate (top1-top3) by validated score, and it **replaces** the
current `_20d` file even if the current file (an extra in the validation) is a little better; the docstring then says so plainly
("weak evidence" or "no evidence of a gain") and why (usually one bimodal function such as Styblinski-Tang or Griewank). If the new
winner is far worse than the current file or the 50-variable configuration (more than about 0.5), something is off (as with
native-only PyGAD, -1.4 against -8.0): stop and ask the user. A group that had no `_20d` file gets one only if the winner beats what
`auto` used before.

## 2. Write the PARAMETERS dict

```bash
<python> campaign.py python .claude/skills/apply-tuned-config/scripts/emit_config.py results/<study>_validation.json [TRIAL]
```

It converts the study's parameters into the experiments' options (for GAdapt through `gadapt_options(complete(...))`, which turns
the search flags such as `pmr_cost_diversity` into option strings such as `"cost_diversity, random, strict"`; SciPy DE's mutation ends
are sorted; PyGAD's adaptive probabilities ordered), rounds floats to 4 significant digits and keeps the order of the existing files.
GAdapt files write every option, even ones the configuration does not use, so that the file says exactly what GAdapt does; PyGAD files
write only the parameters that matter (no `crossover_probability` with blend, no `k_tournament` without tournament). If the winner
uses a PyGAD parameter the experiments do not accept yet (a native crossover's `crossover_probability`), check
`research_experiments/settings/pygad_config_loader.py` first. Check the result against the trial's `config` in the validation file.

## 3. Write the docstring

Read the file being replaced and keep its structure; the existing `_20d` files of an algorithm already tuned at 2,000 per variable
are the model. Every docstring has, in this order:

1. What it is for: algorithm, group, functions and use cases, transform, "with a budget of 2,000 evaluations per variable (40,000
   evaluations)", and how `auto` chooses it.
2. Needs (GAdapt): the minimal gadapt version for the options used (>= 0.6.4 for the columnar diversity selection, >= 0.6.2 for
   adaptive_step) and "Validated with gadapt 0.6.4" (0.6.7 for the gadapt_067 studies; then say whether it uses an option newer than
   the gadapt version that requirements.txt pins; check it, it changes).
3. HOW IT WAS FOUND: study name, trials and random start trials, search space, runs per function and trial, the warm start, the area
   score in one sentence, "This is trial N, the best of the three configurations validated (range)".
4. GAdapt: its diversity rules in words (which rule sets what), and that adaptive_step is not a diversity rule.
5. VALIDATION: the scores of this configuration, the replaced one ("tuned for 10,000 evaluations per variable"), the 50-variable
   configuration and the baseline/defaults; better than the baseline on k of n functions with the Wilcoxon p; then a table of the mean
   log10 gap per function, with notes such as "(about 1e-3: not solved)" from the median gaps.
6. An honest reading: where the gain is, where it is worse, "WEAK EVIDENCE"/"NO EVIDENCE" when that is the truth.
7. The configuration's broad features in words; "Not validated for other numbers of variables, other budgets or ..."; population note.

Only claim what the validation file shows (scores, better/worse counts, medians). Do not describe GAdapt internals you have not
checked in its code.

## 4. Update the documentation of gadapt_experiments

- The package `__init__.py` docstring: the `_20d` entries say "with 20 variables and 2,000 evaluations per variable".
- `README.md`, section "Configurations for 20 variables": remove the algorithm's rows from the older 10,000-per-variable tables, add or
  update its subsection "#### <Algorithm> with 2,000 evaluations per variable" (a table: group, configuration, mean log10 gap
  baseline / 50-variable / previous `_20d` -> new, with a short reading), and fix the intro sentence that lists which algorithms are
  tuned for 2,000 and which still for 10,000.
- The comments in `run` and `run.ps1` that say which `_20d` files are tuned for which budget.

## 5. Smoke run

A short run checks that the files load and `auto` picks them (not the results). From the gadapt_experiments root, with its own
virtual environment (its `requirements.txt` pinned gadapt 0.6.8 on 2026-12-21; the configurations were validated with 0.6.4, the gadapt_067 and gadapt_dvdiv ones with 0.6.7):

macOS:
```bash
bash run --usecase 4 5 --variable_numbers 20 --function_transform shifted --budget_mode evaluations_per_variable \
  --evaluations_per_variable 50 --num_runs 2 --base_output_dir <scratch dir>
```
Windows (PowerShell):
```powershell
.\run.ps1 --usecase 4 5 --variable_numbers 20 --function_transform shifted --budget_mode evaluations_per_variable `
  --evaluations_per_variable 50 --num_runs 2 --base_output_dir <scratch dir>
```
PyGAD (and any strategy off in the run file) must be switched on: add `--pygad_random_mutation_enabled true
--pygad_adaptive_mutation_enabled true` (and, to save time, `--gadapt_diversity_mutation_enabled false --cmaes_enabled false
--scipy_de_enabled false`). Write the flags out in the command: a zsh variable holding them is passed as one argument and silently
ignored. Repeat with `--usecase 4 --function_transform shifted_rotated`. The log (`<scratch dir>/<timestamp>/log/*.log`) must show "configuration '<group>_20d'" with the new values
for the algorithm, and no error or traceback. Use a scratch output directory so the results folder of the project stays clean.

## 6. Commit

One commit per algorithm in gadapt_experiments, on `main` (the user authorized commit and push after each algorithm of this campaign),
titled "<Algorithm> _20d configs for 2,000 evaluations per variable", with a body listing per group the trial, the key parameters and
"previous -> new" validated scores, any weak-evidence note, and the attribution line the session requires. Then push with a time
limit; if the push fails or hangs (it did from the first computer: proxy 403), keep the commit, tell the user, and give them the
command to push. Update `docs/CAMPAIGN_STATE.md` in this repository (status table, results, unpushed commits) and commit it here too.
