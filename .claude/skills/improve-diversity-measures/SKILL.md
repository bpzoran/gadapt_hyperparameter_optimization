---
name: improve-diversity-measures
description: Investigate and improve how GAdapt measures parent diversity (parent structural and parent cost diversity) and variable columnar diversity - trace whether a measure is still informative during a run, test alternative measures as patches on paired runs of the tuned configurations, and carry a winner into the GAdapt library and a retune. Use it whenever the user asks why parent_diversity or variable_columnar_diversity do not help, how to improve, redefine, normalize or rescale these diversity measures or coefficients, whether a measure collapses or saturates, or wants a new diversity measure tried, even if they only name a rule (parent_selection, columnar_selection, pmr_columnar, csr_columnar, the columnar crossover probability).
---

# Improving the parent and columnar diversity measures

The research claim is that GAdapt's diversity rules help convergence (see the diversity-research skill and `docs/CAMPAIGN_STATE.md`).
The leave-one-out ablations of 2026-12-26 found that only the cost diversity of the variable mutation clearly matters; the rules driven by
**parent diversity** and **variable columnar diversity** were neutral in every tuned winner. This skill asks whether that is because of the
rules or because of how the two diversities are **measured**, and how to measure them better.

`<python>` is `.venv/bin/python` (macOS, Linux) or `.venv\Scripts\python.exe` (Windows); on Windows write `set PYTHONPATH=...` /
`$env:PYTHONPATH=...` instead of the inline `PYTHONPATH=... ` prefix. Run everything from the repository root. Keep it cheap: the user cares
about cost. Run long comparisons in the background and do not poll them, and do not run them while a study is running unless the user
agrees (they share the CPUs).

## How GAdapt measures them now

The same code in every vendored release (0.6.4 to 0.6.10) and in the library repository (`../../gadapt_project/gadapt` on the first
computer; read its `CLAUDE.md`, which records the library's own benchmarks):

| Measure | Where | Definition |
|---|---|---|
| Columnar diversity of a decision variable | `operations/decision_variable_update/variable_columnar_diversity_decision_variable_updater.py` | stdev over the population of log(value - min + 1), divided by the same in the first population (re-captured after a saturation reset), clipped to [0, 1]; 0 when all values are equal |
| Parent structural diversity of an offspring pair | `operations/candidate_solution_update/parent_diversity_candidate_solution_updater.py` | mean over the variables of abs(mother - father) / (max - min), rounded to 8 decimals |
| Parent cost diversity of an offspring pair | the same file | abs(cost(father) - cost(mother)) / the absolute cost diversity of the first population, capped at 1 |

Who reads them (the direction matters when you change the scale):

- `population_mutation_rate` "variable_columnar_diversity": mutated candidate solutions = (1 - mean columnar diversity) x the limit:
  more mutation as the population converges (`ga_utils.get_columnar_diversity_rate`).
- `candidate_solution_mutation_rate` "variable_columnar_diversity": mutated variables = mean columnar diversity x the number of variables,
  but at least a fifth of them; it ignores the percentage limit.
- `candidate_solution_mutation_selection` "variable_columnar_diversity": the variables are ranked by their columnar diversity (shuffled
  first) and sampled (roulette wheel by rank favours low keys, so the least diverse variables are mutated most).
- `crossover_probability_method` "variable_columnar_diversity": probability = min + (max - min) x mean columnar diversity.
- `population_mutation_selection` "parent_diversity": the factory adds two selectors, structural and cost, next to random if it is named;
  a composed selector shuffles them and the first usually takes the whole count. Offspring of low parent diversity are favoured; with
  `must_mutate_for_same_parents` offspring of identical parents (structural diversity exactly 0) are taken first.
- `ParentDiversityCandidateSolutionUpdater` is a singleton: its state is shared across GA instances in one process.

## What the benchmarks show (read `docs/CAMPAIGN_STATE.md` for the current state)

- **Ablations of the `_20d` winners** (30 paired runs per function; `results/loo_*_20d-2000.json`): parent diversity selection switched
  to random: separable trial 303 +0.00 (p = 0.87), non-separable trial 78 +0.01; columnar selection in 78 +0.08 (p = 0.97), in separable
  trial 196 redundant (-9.01 against -9.00); columnar crossover probability in 78 -0.01 (its tuned range is 0.319 to 0.319) and in rotated
  trial 90 -0.09; pmr_columnar in 90 +0.33 (p = 0.061, Styblinski-Tang and Griewank: the only hint).
- **Usage**: the search keeps choosing these rules (columnar selection in all top-10 trials of the separable and non-separable full6 /
  full7 studies, parent diversity in all of non-separable, pmr_columnar and the columnar crossover in rotated full8), well above their
  share in the random start, yet switching them off changes nothing. Preferred is not the same as useful.
- **Single-rule studies** (120 trials each, one validation): every rule beat the no-diversity control on separable functions, and
  csr_columnar and parent_selection did on rotated (with adaptive_step); weak evidence.
- **"Opposite" variant of trial 196** (columnar and parent diversity instead of cost diversity): still solves every run, but needs 22 %
  of the budget instead of 14 % (p = 1e-10).
- **Traces** (`scripts/trace.py`, 2026-12-26, 1-2 runs per function):
  - In the small-population winners (78: population 11; 303: population 14) all three measures fall below 0.01 within the first 1 % of
    the budget. After that a rate driven by them is a constant, and a ranking by them is decided by tiny differences or ties: parent
    structural diversity is exactly 0 for every candidate solution after 10 % (Griewank, 78) or 50 % (Rastrigin, 303), and parent cost
    diversity is 1e-15 to 1e-17 with mostly ties.
  - These winners make 1-2 offspring per generation and mutate 94-100 % of them, so the parent diversity selection has **no choice to
    make**: any measure gives the same result. This alone explains the neutral parent diversity ablations. With `from_top_to_bottom`
    parent selection (78) the parents are always neighbours in the ranking, so a rank-based cost measure is constant.
  - In the rotated winner (90: population 185, about 60 offspring per generation, 75-78 % mutated) the columnar diversity falls below 0.01
    at about 20 % of the budget, and the saturation resets (every 4 generations without improvement) make it jump back up.
- The library's `CLAUDE.md` ("Ideas not yet tested") already notes that both diversity coefficients are relative to the first population
  and fall to ~0 early, and that the cost measure log(cost - min + 1) is not scale-free. `adaptive_step_diversity_lookback` (0.6.8) fixed
  this for the adaptive_step target only.

## Workflow

### 1. Diagnose before changing anything

Trace the configuration that uses the rule (with the study's GAdapt on the path):

```bash
PYTHONPATH=vendor/gadapt-0.6.7:. <python> .claude/skills/improve-diversity-measures/scripts/trace.py gadapt-067-nonseparable-20d-2000-shifted-area 78 --runs 3
PYTHONPATH=vendor/gadapt-0.6.10:. <python> .claude/skills/improve-diversity-measures/scripts/trace.py gadapt-0610-all-20d-2000-shifted-rotated-area 90 --functions styblinski_tang griewank --runs 3
```

It prints, per function, the offspring per generation and the share mutated, then each measure at 1-100 % of the budget (mean, share of
exact zeros, share of distinct values) and when its mean first falls below 0.01. Read it like this:

- **Mutated near 100 %**: the candidate-solution selection cannot matter in this configuration. Test the measure where it has a choice
  (step 2), not here.
- **Collapse within a few % of the budget**: a rate or crossover probability driven by the measure is a constant for most of the run.
- **Low share of distinct values or many zeros**: a ranking by the measure is mostly the random tie-break.

### 2. Pick configurations where the measure can matter

A measure can only be judged where its rule is used and has a choice: enough offspring per generation and fewer mutated than offspring
(selection rules), or a rate or probability that is not clipped at a bound. Candidates:
- the `_20d` winners that use the rule (separable 303, non-separable 78, rotated 90) and the `_2d` winners (the validations of the
  `gadapt-noas-*-2d-2000-*` studies; larger offspring numbers than the 20-variable winners in some groups);
- the winners of the single-rule studies (`gadapt-div-only-<rule>[-as]-*-20d-2000-*`), which had the rule forced on;
- the winners of `gadapt-noas-{nonseparable,all}-20d-2000-*` (20 variables, no adaptive_step, at least one diversity rule; running or done
  since 2026-12-26), where diversity has to do the work;
- if none has a choice, a variant of a winner with a larger population, named as such (it is not a tuned configuration).
Trace them first; drop the ones where the rule is inert.

### 3. Write the variant as a patch

`scripts/measures.py` holds the variants; each replaces one method of the vendored library at run time, so no library file changes and
every release can be tested. Present now (each with its hypothesis in the code):

| Variant | Change |
|---|---|
| `columnar_linear` | stdev of value / range instead of the log of (value - min + 1): position-free (the log makes the measure depend on where the population sits, so a shifted optimum changes it) |
| `columnar_lookback` | relative to the widest spread of the last 20 generations instead of the first population |
| `parent_structural_spread` | abs(difference) / the population's current spread of the variable instead of / range; not rounded |
| `parent_cost_rank` | the parents' distance in the current cost ranking instead of the cost difference / the first population's spread |

Done since: the rotation-invariant population diversity is in gadapt as an operator (`directional_diversity_probability`, after 0.6.12; a clear gain on
rotated and non-separable functions, see `analysis/directional_diversity/`).

Ideas not written yet: a reference that follows stagnation (`generations_without_improvement`) instead of
time; rank or log scales for the columnar rate. To add one: a function, one entry in `VARIANTS` (name, what changes), one branch in
`apply()`. `apply("current")` must stay bit-identical to an unpatched run: check a seeded run with and without it after every change to
`measures.py` (both gave the same gaps on 2026-12-26).

### 4. Compare on paired runs

```bash
PYTHONPATH=vendor/gadapt-0.6.7:. <python> .claude/skills/improve-diversity-measures/scripts/compare.py gadapt-067-nonseparable-20d-2000-shifted-area 78 results/measures_nonseparable_78.json --variants columnar_linear columnar_lookback parent_structural_spread parent_cost_rank --off '{"population_mutation_selection": "random", "candidate_solution_mutation_selection": "random"}' --runs 30 --workers 14
<python> analysis/ablation/analyze_loo.py results/measures_nonseparable_78.json
```

"as tuned" is the library's measure; `--off` adds the rule switched to random (the parameter changes that the ablation used, see
`analysis/ablation/run_loo.py`). Diff above 0 means worse than the library's measure. 30 runs per function, a seed offset that no study,
validation or earlier comparison used (default 444444; the traces use 555555; the ablations used 777777; record new ones in
CAMPAIGN_STATE). A comparison of 6 configurations x 5 functions x 30 runs takes about 15-30 minutes on 14 workers.

### 5. Decide honestly

- A better measure must beat the library's measure (Holm p < 0.05, more functions better than worse) **and** make the rule beat random
  (`--off`), which the current measures do not. A variant that only beats the current measure while the rule stays no better than random
  does not support the claim.
- A loss is not final: the configuration was tuned for the old measure. A gain is meaningful, a small loss is inconclusive.
- Look at the per-function table: Styblinski-Tang and Griewank flip between basins, so their means move with a few runs; check the runs
  reaching 1e-8.
- Record the result, positive or not, in `docs/CAMPAIGN_STATE.md` (a "Diversity measures" section: variant, configuration, offset,
  diff, p, functions), and the result file in `results/` (add a `.gitignore` exception like `!results/loo_*_20d-2000.json`).

### 6. Carry a winner into the library and the tuning

Only after the user agrees:
1. Implement it in the GAdapt repository as an **opt-in** option (a new GA parameter or token, default off), following its `CLAUDE.md`:
   bit-identical seeded runs when off (check against `git archive HEAD`), docstring and README entries, its own paired benchmark recorded
   there. That repository says: do not commit, push or bump the version unless asked.
2. When it is released, vendor it and run a short warm-started tuning with the option in the search (the test-new-gadapt-options skill),
   then ablate the new winner again (`analysis/ablation/run_loo.py`).
