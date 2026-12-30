# State of the 20-variable, 2,000-evaluations-per-variable tuning campaign

Last updated 2026-12-28. This file is the hand-off between computers: what was decided, what has run, what the results are and what is
left. The skills in `.claude/skills/` describe how to do the work; this file says where it stands. Update it whenever a step finishes.

## The two goals

1. **Retune all five algorithms** of `gadapt_experiments` (GAdapt, PyGAD random, PyGAD adaptive, CMA-ES, SciPy DE) for 20 variables
   and 2,000 evaluations per variable (40,000 evaluations per run), and write the winners into the `_20d` configuration files of
   `gadapt_experiments`. After each algorithm: apply, commit, push (if the push fails, commit only), then the next algorithm.
2. **The research claim:** GAdapt's diversity mutation rules contribute to convergence. Each rule working on its own is enough; they
   need not work together. The claim is tested with one study per rule, two GAdapt controls without diversity, and a cross-library
   baseline (tuned PyGAD with random mutation).

## Rules agreed with the user

- 20 variables, 2,000 evaluations per variable, **area scoring** (see below), same groups and design as the earlier 10,000-per-variable
  campaign (`run_20d_campaign.sh`).
- Warm starts from the validated winners of the 10,000-per-variable studies (`campaign_20d_2000.json`).
- New results **replace** the previous `_20d` files, even when the previous file validates a little better; the docstring then says
  so ("weak evidence" / "no evidence of a gain").
- GAdapt (full6 space): every configuration has **at least one diversity mutation rule**, and no parameter is tuned that does not change
  the run (inactive parameters are not suggested).
- PyGAD: parent selection may use the experiments' custom roulette wheel. The first rule was "PyGAD only with its own (native)
  crossovers"; on 2026-12-20 the user changed it to **retune PyGAD with the experiments' blend crossover allowed** (native-only PyGAD was
  a straw man: separable -1.39 against -8.03 with blend).
- `adaptive_step` (a one-fifth-success step size) is **not** a diversity rule. The user allowed it as a non-diversity alternative in the
  first control and in the single-rule spaces whose rule does not touch the variable mutation (the `+as` spaces). The full6 space
  counts it as diversity (a known quirk, kept for comparability; no full6 winner relies on it alone).
- Two controls: `div-none+as` (no diversity, adaptive_step allowed) and `div-none` (no diversity, no adaptive_step; added 2026-12-19).
- The user declined (for now) the five single-rule studies without adaptive_step (`div-only-<rule>` without `+as`, about 7.5 h).
- If something is unclear, ask the user before proceeding.

## Area scoring

A run that reaches a gap of 1e-8 counts as a gap of 1e-8 x A, where A (0 to 1) is the normalized area under its convergence curve: the
log10 of the best gap so far, clipped to [1e-8, 1e2], over the budget. So of two solved runs the faster one scores lower. A run that
does not reach 1e-8 keeps its final gap: speed does not count for unsolved runs. Scores are means of log10 gaps (lower is better);
a failed configuration gets the penalty log10 = 6. Code: `gadapt_hpo/evaluation.py` (`TargetRecorder.curve`, `convergence_area`,
`area_gap`). Area scores are not comparable with the fixed-target scores of the 10,000-per-variable campaign.

## Design of each study

| Strategy | Trials (random start) | Search space |
|---|---|---|
| GAdapt | 250 (40) | full6 |
| PyGAD random / adaptive | 200 (30) | native, or standard with `blend` |
| CMA-ES | 100 (20) | standard (population_size, sigma_fraction) |
| SciPy DE | 150 (30) | standard |
| GAdapt diversity spaces | 120 (25), no warm starts | div-* |
| GAdapt 0.6.7 retune (`gadapt_067`) | 100 (20), warm start from the full6 2000/variable studies | full7 |
| GAdapt separable, three diversity rules (`gadapt_dvdiv`) | 400 (40), 10 warm starts, separable only, top 5 validated, gadapt 0.6.7 | dvdiv-pd |
| GAdapt 0.6.10 retune (`gadapt_0610`) | 100 (20), rotated only, warm start from the full7 rotated study | full8 |
| GAdapt 0.6.11 retune (`gadapt_0611`) | 150 (25), all three groups, 23 warm starts from the current winners (see below) | full7-0611 |

Runs per function and trial: separable and non-separable 8, rotated (all ten functions, shifted and rotated) 4; 4 instances.
Validation: the top 3 trials with 10 fresh-seed runs per function, plus the baseline and the extras of `campaign_20d_2000.json` (the
current `_20d` file and the 50-variable configuration).

Groups: separable = sphere rastrigin styblinski_tang high_conditioned_elliptic levy (use cases 4 6 11 15 16), shifted;
non-separable = rosenbrock ackley griewank schwefel_1_2 expanded_schaffer_f6 (use cases 5 7 8 13 14), shifted;
rotated = all ten, shifted_rotated.

Study names: `<strategy>-<separable|nonseparable|all>-20d-2000-<shifted|shifted-rotated>[-blend]-area`; diversity studies
`gadapt-<space with _ and + as ->-<label>-20d-2000-<transform>-area`. Each study is `results/<name>.db` with
`results/<name>_validation.json`.

## Status

| Step | Status | Applied to gadapt_experiments |
|---|---|---|
| GAdapt (full6, area) | done | commit 3897eb3 (separable trial 196, non-separable 245, rotated 119) |
| Diversity studies (9 spaces) + `div-none` | done | - (research only) |
| PyGAD random, native crossovers | done, **not applied** (straw man) | - |
| CMA-ES | done | commit b77b002 (trials 49, 31, 52) |
| SciPy DE | done | commit abcd317 (trials 3, 116, 118; non-separable `_20d` is new) |
| PyGAD random, blend | done 2026-12-20 | commit 835a579 (trials 35, 167, 141) |
| PyGAD adaptive, blend | done 2026-12-20 | commit 2c87c0d (trials 172, 132, 148); README and run comments updated |
| GAdapt 0.6.7 retune (full7, `gadapt_067`) | done 2026-12-20 | commit f3938d2 (non-separable trial 78, rotated 91; separable unchanged), pushed |
| GAdapt separable dvdiv-pd (`gadapt_dvdiv`) | done 2026-12-21 | commit 09168b4 (separable trial 303; rebased from f31c086) and 9bde072 (version notes), **not pushed** |
| GAdapt 0.6.10 retune, rotated (full8, `gadapt_0610`) | done 2026-12-25 | commit d13891d (rotated trial 90), pushed |
| GAdapt 0.6.11 retune (full7-0611, `gadapt_0611`) | finished 2026-12-28 04:12; no group beats its current `_20d` winner (see below) | - |
| Cross-comparison | not started | - |

The five gadapt_experiments commits above (3897eb3, b77b002, abcd317, 835a579, 2c87c0d) are pushed to GitHub (2026-12-20). Every `_20d`
configuration of every algorithm is tuned for 2,000 evaluations per variable: the retune is complete. f3938d2 (GAdapt non-separable and rotated
from the 0.6.7 retune) is pushed too; 09168b4 (GAdapt separable trial 303) and 9bde072 (gadapt version notes) are not pushed yet.

Rough durations on a 14-core Mac: GAdapt group 1.5-2 h; diversity space ~1.5 h (all three groups); PyGAD ~9 h per variant (rotated is
6 h of it); CMA-ES ~40 min; SciPy DE ~40 min; gadapt_067 (100 trials) ~1 h separable, ~1.3 h non-separable, ~45 min rotated; gadapt_dvdiv (400 trials, separable) ~4.5 h plus ~30 min of validation.

## Results (validated, mean log10 area gap, 10 runs per function; lower is better)

### Winners applied to gadapt_experiments (previous `_20d`, tuned at 10,000 per variable -> new)

| Algorithm | Separable | Non-separable | Rotated |
|---|---|---|---|
| GAdapt | -8.97 -> -9.00 | -4.71 -> -4.67 (weak: better on Schwefel 1.2, worse on Griewank) | -2.03 -> -2.51 |
| CMA-ES | -6.91 -> -6.75 (no evidence: Styblinski-Tang runs) | -7.18 -> -7.19 | -6.95 -> -6.96 |
| SciPy DE | -8.82 -> -8.81 | none (50-D config -4.86) -> -5.87 | +0.43 -> -2.71 |
| PyGAD random (blend) | -8.03 -> -8.67 | -3.39 -> -3.57 (weak: Schwefel 1.2) | -2.37 -> -2.36 (no evidence) |
| PyGAD adaptive (blend) | -6.82 -> -7.67 | -2.72 -> -3.06 (50-D config -3.10: weak) | -0.22 -> -1.80 (50-D config -1.81) |
| PyGAD random (native only, not applied) | -8.03 -> -1.39 | -3.39 -> -0.58 | -2.37 -> +0.35 |

In every PyGAD blend study all 20 best trials used the blend crossover and the roulette wheel selection.

### GAdapt 0.6.7 retune (full7 = full6 + the two adaptive_step options of gadapt 0.6.7; studies `gadapt-067-*`)

The new options: `adaptive_step_min_success_rate` (flag `as_diversity_target` + the rate, 0.01-0.2 log: the target success rate of
adaptive_step follows the cost diversity) and `csm_adaptive_step` ("adaptive_step" added to candidate_solution_mutation_selection), both
only with adaptive_step. Warm start: the top 3 validated full6 configurations of each group, plus the best adaptive_step trial with the
new options added (0.05 / selection / both). Validation on gadapt 0.6.7. Re-run on 0.6.7, the current non-separable and rotated `_20d`
score exactly as on 0.6.4; the separable one (trial 196) scores -8.991 against -9.001, because it uses the decay of the lower bound of the
standard deviation, which gadapt 0.6.6 changed (floor 1e-15 instead of 1e-9, and a restart cycle).

gadapt 0.6.8 (gadapt_experiments requirements.txt since 2026-12-20) only adds the opt-in `adaptive_step_diversity_lookback` (the
diversity-driven adaptive_step target relative to the diversity N generations ago instead of the first population; only with
adaptive_step_min_success_rate). With it off, seeded runs of the three GAdapt `_20d` configs are identical on 0.6.7 and 0.6.8 (checked
2026-12-21), so no study needs a re-run. Not vendored and not tuned: the diversity target lost in every group of the 0.6.7 retune.

| Group | Current `_20d` | New winner | New options in it |
|---|---|---|---|
| Separable | -8.991 (trial 196) | -8.986 (trial 53): not applied, no gain | none |
| Non-separable | -4.673 (trial 245) | **-4.869** (trial 78), better on all 5 functions: applied | none |
| Rotated | -2.505 (trial 119) | **-2.806** (trial 91), weak (Styblinski-Tang): applied | none |

Adding the diversity target (0.05) to a good adaptive_step configuration made it worse in every group (search scores -8.71 -> -5.09,
-5.02 -> -4.23, -2.23 -> -1.39); no top trial uses it. The selection was neutral on separable and non-separable; on rotated it looked
better in the search (-2.23 -> -2.48, 5 of the 6 best trials) but its two validated configurations (-2.06, -2.33) lost to the current one.
For the research: a negative result for the diversity-driven target of adaptive_step.

### GAdapt 0.6.10 retune, rotated (space full8; study `gadapt-0610-all-20d-2000-shifted-rotated-area`)

full8 = full7 + the learned coordinates (`learned_coordinates` + `learned_coordinates_probability`, 0.05-1), the crossover "arithmetic"
(both gadapt 0.6.10) and the "adaptive_step" rate of the decision variables (`csr_adaptive_step`). Warm start: the three validated full7
configurations, trial 91 with each new option, and the configuration of 40 individuals from the task of the learned coordinates. The
current `_20d` (trial 91) gives the same seeded runs with 0.6.7 and 0.6.10. About 1 h 15 min on 16 cores, validation included.

| Candidate | Validated | On the published instances (final gap, 20 paired seeds) |
|---|---|---|
| **trial 90 (applied)** | **-3.507** | **-3.26** (19 of 20 seeds better than trial 91, p = 0.00001) |
| trial 94 / trial 72 | -3.141 / -2.643 | not run |
| trial 91 + learned coordinates 0.5 | -3.027 | -2.59 (15 of 20 seeds better than trial 91, p = 0.014) |
| trial 91 (replaced) | -2.806 | -2.13 |
| trial 91 + "adaptive_step" rate | -2.305 | not run |
| baseline | -0.027 | not run |

Trial 90 against 91 on the published instances: Schwefel 1.2 +1.96 -> -4.13, Rosenbrock -2.86 -> -4.99, Levy -4.92 -> -7.30, elliptic
6.24 -> 5.43; a little worse on Rastrigin (1.17 -> 1.38, 1/19) and Schaffer F6 (0.80 -> 0.84, 7/13); no evidence on Styblinski-Tang and
Griewank. All 12 best trials use the learned coordinates (0.62-0.79), the diversity target (0.012-0.022) and BLX. The arithmetic crossover
(5 feasible trials) and the "adaptive_step" rate (6) are in none of them. Open: `adaptive_step_diversity_lookback` (0.6.8) is not in full8,
because the target lost in the 0.6.7 retune; now that the best trials use the target, it is worth a test. Separable and non-separable were
not tuned with 0.6.10.

### GAdapt separable with three diversity rules (space dvdiv-pd; study `gadapt-dvdiv-separable-20d-2000-shifted-area`)

Asked by the user: separable only, no adaptive_step; decision_variable_mutation must contain cost_diversity and/or
variable_columnar_diversity (random, normal_distribution optional); population_mutation_selection "parent_diversity" or
"parent_diversity, random"; population_mutation_rate must contain cost_diversity and/or variable_columnar_diversity (random, strict
optional). Rule check: `dvdiv_pd_violation` in search_space.py. 400 trials (40 random), 8 runs per function, gadapt 0.6.7; 10 warm starts
(the five best full6 trials that meet the rules, gadapt-067 trial 80, div-all trial 106, trial 196 with parent_diversity alone and with
random, trial 208 with random); top 5 validated plus trial 196 unchanged. 348 of the 400 finished trials were feasible (one trial was interrupted by a pause).

| Candidate | Validated | Sphere | Rastrigin | Styblinski-Tang | Elliptic | Levy |
|---|---|---|---|---|---|---|
| **trial 303 (applied)** | **-9.007** | -9.34 | -8.74 | -9.21 | -8.51 | -9.22 |
| trial 245 | -9.003 | -9.38 | -8.66 | -9.19 | -8.56 | -9.22 |
| trial 196 (current `_20d`, no parent_diversity) | -8.991 | -9.32 | -8.71 | -9.19 | -8.55 | -9.19 |
| trials 345 / 385 / 372 | -8.988 / -8.982 / -8.954 | | | | | |

Weak evidence: 303 beats 196 by 0.016 (4 of 5 functions, worse on the elliptic), less than the spread of the top 5; every candidate
solves every function. Applied because it is as good and uses three diversity rules (pmr cost_diversity, pms parent_diversity, dv
cost_diversity). In the search "parent_diversity, random" beat parent_diversity alone (27 of the 30 best trials), and all 30 best mutate
the decision variables by "cost_diversity, random" (none by columnar diversity); pmr stayed "cost_diversity, random, strict". Adding
parent_diversity to 196 directly scored -8.94 (alone) and -8.99 (with random) in the search, against -9.04 for the best trial.

### Diversity studies (best validated configuration of each space)

| Space | adaptive_step | Separable | Non-separable | Rotated |
|---|---|---|---|---|
| div-none (control 2) | no | -7.19 | -3.26 | -2.02 |
| div-none+as (control 1) | allowed | -8.75 | -3.18 | -2.03 |
| div-only-pmr_cost+as | allowed | -9.02 | -3.28 | -1.50 |
| div-only-pmr_columnar+as | allowed | -8.99 | -3.04 | -1.84 |
| div-only-parent_selection+as | allowed | -8.93 | -2.90 | -2.25 |
| div-only-csr_columnar+as | allowed | -8.25 | -3.52 | -2.38 |
| div-only-columnar_selection+as | allowed | -8.69 | -3.04 | -1.58 |
| div-only-dv_columnar | no | -8.74 | -2.61 | -0.60 |
| div-only-dv_cost | no | -8.69 | -2.35 | -2.01 |
| div-all | no | -8.50 | -3.16 | -2.28 |

Every winner of the six `+as` spaces uses adaptive_step. Reading: on separable every rule beats control 2 by 1.1-1.8; on rotated
csr_columnar, parent_selection and div-all beat both controls by 0.2-0.35; on non-separable only csr_columnar (and barely pmr_cost) beat
both. These are single 120-trial searches with 10 validation runs: the cross-comparison is what can support a claim.

Rule names: pmr = population_mutation_rate (how many candidate solutions are mutated), csr = candidate_solution_mutation_rate (how many
decision variables of a mutated candidate solution are mutated), dv = decision_variable_mutation (how a variable is mutated);
`_cost` = by cost diversity, `_columnar` = by variable columnar diversity; parent_selection = population_mutation_selection with
parent_diversity; columnar_selection = candidate_solution_mutation_selection with variable_columnar_diversity.

### Ablations of GAdapt separable trial 196 (50 paired runs; `analysis/ablation/`)

- As tuned -9.00 (50/50 solved); without pmr cost diversity -8.79 (49/50: one Rastrigin run stuck at 0.99); without the columnar
  selection -9.01 (redundant); without dv cost diversity (random only) -1.74 (0/50); without all three -1.65 (0/50).
- Parent diversity added to trial 196: neutral (ratios ~1, p >= 0.23).
- "Opposite" (columnar and parent diversity instead of cost diversity): -8.77, 50/50 solved, but reaches 1e-8 at 22 % of the budget
  against 14 % (p = 1e-10).

### Influence of each diversity rule in the current `_20d` winners (leave-one-out; 2026-12-26)

The user's decision (2026-12-26): the claim is argued from the tuned winners, which combine diversity rules, not from one tuned study
per rule. The single-rule studies without adaptive_step were stopped (div-only-pmr_cost done in all three groups: -6.71 / -3.38 / -2.20
against control 2's -7.19 / -3.26 / -2.02; div-only-pmr_columnar separable paused at 84 of 120 trials; the other three not started).

Ablation (`analysis/ablation/run_loo.py`, `analyze_loo.py`; `results/loo_<group>_20d-2000.json`): each diversity rule of the winner
switched back to random, nothing tuned again; also all of them, and adaptive_step replaced by random mutation as a reference (it is not a
diversity rule). 30 paired runs per function (seed offset 777777, the study's shifts), 20 variables, 2,000 evaluations per variable.
Diff = variant minus winner in mean log10 area gap (above 0: the rule helps); p = paired Wilcoxon over all runs, Holm over the variants.
Separable and non-separable with gadapt 0.6.7, rotated with 0.6.10.

| Winner | Variant | Diff | p | Runs reaching 1e-8 |
|---|---|---|---|---|
| Separable trial 303 (-9.00) | - dv cost diversity | **+7.37** | 9e-26 | 0 / 150 (winner 150) |
| | - pmr cost diversity | +0.02 | 0.15 | 150 |
| | - parent diversity selection | +0.00 | 0.87 | 150 |
| | - all three | +7.39 | 9e-26 | 0 |
| Non-separable trial 78 (-4.82) | - pmr cost diversity | -0.16 | 1 | 68 (winner 66) |
| | - parent diversity selection | +0.01 | 1 | 65 |
| | - columnar selection | +0.08 | 0.97 | 65 |
| | - crossover columnar diversity (its range is 0.319-0.319) | -0.01 | 1 | 66 |
| | - all four | +0.20 | 0.97 | 62 |
| | - adaptive_step (reference) | **+4.49** | 4e-20 | 0 |
| Rotated trial 90 (-3.60) | - pmr columnar diversity | +0.33 | 0.061 | 114 (winner 124) |
| | - crossover columnar diversity | -0.09 | 0.0036 | 126 |
| | - diversity target of adaptive_step | -0.01 | 0.075 | 124 |
| | - all three | +0.05 | 0.0067 | 122 |
| | - adaptive_step and its target (reference) | +0.14 | 0.0076 | 121 |

- Separable: the cost diversity of the variable mutation is essential (as in the trial 196 ablation); the other two rules are neutral.
- Non-separable: no diversity rule of trial 78 has a measurable effect, alone or together; its strength is adaptive_step.
- Rotated: a trade-off, no net effect. Without the diversity rules the easy functions are reached a little faster (Sphere, Ackley about
  -0.05, significant on every pair), Griewank is solved 30 of 30 times instead of 27, but Styblinski-Tang only 5 of 30 instead of 12 (raw
  p 0.046). Without pmr_columnar alone: Styblinski-Tang 7 and Griewank 23 solved (+0.33 overall, p 0.061): suggestive, not significant.
  The overall p of the rows with a small mean comes from the small, consistent gains on the easy functions. Even adaptive_step matters
  little here (+0.14): the learned coordinates of gadapt 0.6.10 carry this configuration.

Usage of each rule among the studies where it was optional (share of trials: top 10 / all completed / random start):

| Rule | Separable (full6, 250 trials) | Non-separable (full7, 100) | Rotated (full8, 100) |
|---|---|---|---|
| pmr_cost | 100 / 93 / 64 % | 100 / 93 / 54 % | 0 / 21 / 70 % |
| pmr_columnar | 0 / 13 / 58 % | 0 / 10 / 62 % | 100 / 62 / 50 % |
| parent_selection | 0 / 48 / 64 % | 100 / 93 / 62 % | 0 / 12 / 70 % |
| csr_columnar | 0 / 10 / 50 % | 0 / 11 / 15 % | 0 / 9 / 60 % |
| columnar_selection | 100 / 80 / 69 % | 100 / 93 / 77 % | 0 / 12 / 60 % |
| dv_cost | 100 / 84 / 25 % | 0 / 4 / 0 % | 0 / 5 / 20 % |
| crossover by columnar diversity | 0 / 17 / 44 % | 90 / 82 / 46 % | 90 / 55 / 20 % |
| crossover by cost diversity | 0 / 10 / 47 % | 0 / 9 / 31 % | 10 / 39 / 40 % |
| diversity target of adaptive_step | (not in full6) | 0 / 12 / 31 % | 100 / 46 / 30 % |
| adaptive_step (not a diversity rule) | 0 / 9 / 47 % | 100 / 91 / 77 % | 100 / 90 / 50 % |

The usage shows what the search prefers (TPE concentrates on what worked), not cause; the ablation is the test. Every top-10 trial of
every group uses at least two diversity rules, yet only dv_cost (separable) has a clear effect when switched off.

### GAdapt without adaptive_step at 20 variables, non-separable and rotated (full6-noas; 2026-12-26)

Studies `gadapt-noas-nonseparable-20d-2000-shifted-area` and `gadapt-noas-all-20d-2000-shifted-rotated-area` (250 trials each,
gadapt 0.6.7, at least one diversity rule, warm-started from the best validated 20D configurations without adaptive_step). Validation,
10 runs per function (mean log10 area gap):

| Group | Winner | Control 2 (random only, no adaptive_step) | With adaptive_step | GAdapt default |
|---|---|---|---|---|
| Non-separable | −3.55 (trial 189: dv cost_diversity only, population 208) | −3.26 (div-none trial 95) | −4.87 (trial 78) | −1.16 |
| Rotated | −2.52 (trial 226) | −2.02 (div-none trial 97) | −2.81 (gadapt-067 trial 91) | −0.05 |

Rotated trial 226 uses many rules at once: pmr cost_diversity, parent_diversity selection, csr "variable_columnar_diversity, random",
columnar selection "variable_columnar_diversity, random", dv "variable_columnar_diversity, cost_diversity, random", blx, population 254.
Its gain over control 2 is on Styblinski-Tang (−2.58 vs 0.51), Levy (−5.74 vs −4.43) and Griewank (−8.54 vs −7.88); it is
worse on Ackley (−7.37 vs −8.47). Leave-one-out ablations of both winners: cases nonseparable-noas and rotated-noas of
`analysis/ablation/run_loo.py` (30 runs per function, offset 777_777; finished 2026-12-27). Diff = variant − as tuned (negative: the
variant is better); Holm-corrected paired Wilcoxon over all runs; per-function significant changes as "worse / better":

| Winner | Variant | Score | Diff | Holm p | Worse / better |
|---|---|---|---|---|---|
| Non-separable 189 | as tuned | −3.33 | | | |
| | − dv cost diversity (= all rules removed) | −3.41 | −0.08 | 0.038 | Ackley, Schwefel 1.2 / − |
| Rotated 226 | as tuned | −2.17 | | | |
| | − pmr cost diversity | −2.20 | −0.04 | 1 | |
| | − parent diversity selection | −2.27 | −0.10 | 0.46 | − / Ackley |
| | − csr columnar diversity | −2.26 | −0.09 | 0.88 | |
| | − columnar selection | −2.26 | −0.10 | 0.2 | |
| | − dv columnar diversity | −2.20 | −0.03 | 1 | |
| | − dv cost diversity | −2.33 | −0.16 | 0.095 | |
| | − all diversity rules | −2.15 | +0.02 | 1 | Schwefel 1.2 / Ackley |

- 189: removing cost diversity is better overall only through Griewank (−7.53 vs −6.73), and significantly worse on Ackley and
  Schwefel 1.2 (1.31 vs 0.92): a mixed, small effect. The large-population configuration does not depend on its diversity rule.
- 226: no rule helps; every single removal is neutral or slightly better, and removing all of them gives the same score. With 30 runs,
  226 scores −2.17 instead of the validated −2.52: its validated gain over control 2 came mostly from Styblinski-Tang (−2.58 in
  validation, 0.13 here), which does not reproduce. Removing parent diversity selection improves Ackley (−8.53 vs −7.33), the function
  where 226 lost to control 2.
- So neither large-population winner without adaptive_step gives evidence that the diversity rules help; the only decisive rule
  remains dv cost diversity in separable trial 303 (population 14).

### Winners and baselines on 11 non-separable functions, 6 of them new (2026-12-26)

The 5 functions of the non-separable group and 6 that no study was tuned on (EXTRA_BENCHMARKS of the registry: Zakharov, Powell,
Brown, Salomon, Happy Cat, Schwefel 2.21), shifted, 20 variables, 2,000 evaluations per variable, 20 paired runs per function, seed
offset 222_222 (`analysis/nonseparable_extra/run_extra.py`, `results/nonseparable_extra_20d-2000.json`). Mean log10 area gap:

| Configuration | 5 campaign | 6 new | All 11 |
|---|---|---|---|
| Trial 78 (current non-separable `_20d`, adaptive_step) | −4.96 | −3.71 | −4.27 |
| Control 1 (div-none+as trial 82) | −3.07 | −3.12 | −3.10 |
| Trial 189 (noas non-separable, cost diversity) | −3.41 | −2.62 | −2.98 |
| PyGAD random (blend, trial 167) | −3.37 | −2.60 | −2.95 |
| Trial 226 (noas rotated, many diversity rules) | −3.32 | −2.32 | −2.77 |
| Control 2 rotated (div-none trial 97) | −3.28 | −2.12 | −2.65 |
| Control 2 non-separable (div-none trial 95) | −3.21 | −2.15 | −2.63 |
| GAdapt default | −1.21 | −1.46 | −1.34 |

- Without adaptive_step, diversity beats random only on the new functions as well: trial 189 is better than control 2 (95) on all 6
  new functions (−0.46, paired Wilcoxon over the runs p 2e-13) and trial 226 on 5 of 6 (−0.17, p 9e-05).
- Trial 189 ties tuned PyGAD random (−0.03 over all 11, p 0.07); trial 226 is a little worse than it.
- Trial 226 is the best of all on Griewank (−8.68; control 2 −7.3, trial 189 −7.07, trial 78 −3.53).
- adaptive_step still wins overall (Schwefel 1.2, Zakharov, Powell, Rosenbrock) but loses on Griewank, Happy Cat, Salomon and
  Schwefel 2.21; control 1 reaches −7.19 on Schwefel 2.21, where every configuration without adaptive_step stays near −1.

### adaptive_step together with cost diversity (non-separable, 20 variables; 2026-12-26)

GAdapt's composed decision-variable mutator picks one of its mutators at random per mutated variable, so
`"cost_diversity, adaptive_step"` uses each about half the time (full6/full7 never allow the pair: the README says adaptive_step is
meant to be used on its own). Screen without tuning, 20 paired runs per function, seed offset 333_333
(`analysis/combine/run_combine.py`, `results/combine_nonseparable_20d-2000.json`); diff against noas trial 189:

| Configuration | Score | Diff | Holm p | Griewank (solved) | Schwefel 1.2 |
|---|---|---|---|---|---|
| noas trial 189 (cost diversity only) | −3.42 | | | −7.05 (15/20) | 0.87 |
| 189 + adaptive_step | −3.45 | −0.03 | 0.82 | −7.40 (16/20) | 0.78 |
| trial 78 (adaptive_step only) | −4.77 | −1.35 | 8e-05 | −2.87 (3/20) | −8.37 |
| 78 + cost diversity | −4.13 | −0.71 | 0.004 | −1.53 (0/20) | −7.16 |

Adding one mutator to the other configuration does not combine their strengths: 189 barely uses the mutation (10% of the offspring,
6.5% of the variables), so adaptive_step changes nothing there, and cost diversity makes trial 78 worse on Griewank. Griewank depends
on the rest of the configuration (189: population 208, blx crossover; 78: population 11), and control 2 (random only) also reaches
−7.33 on it, so the Griewank gain is not a gain of the diversity rule.

Tuned pair (space `full7-pair`, strategy `gadapt_pair`, gadapt 0.6.7: adaptive_step and cost diversity both on, columnar/random/normal
off; 200 trials, warm starts from full7 trials 78/1/3 and noas trials 189/143/217 with the pair added; finished 2026-12-27 01:55).
The tuner returned to the small-population style of trial 78 (populations 5-8, uniform crossover). Validation, 10 runs per function on
fresh seeds (`results/gadapt-pair-nonseparable-20d-2000-shifted-area_validation.json`), mean log10 area gap:

| Configuration | Population | Rosenbrock | Ackley | Griewank | Schwefel 1.2 | Exp. Schaffer F6 | Score |
|---|---|---|---|---|---|---|---|
| pair top1 (trial 151) | 5 | −3.31 | −8.86 | −3.31 | −8.00 | 0.03 | −4.69 |
| pair top2 (trial 104) | 5 | −3.42 | −8.91 | −2.91 | −6.78 | −0.03 | −4.41 |
| pair top3 (trial 101) | 8 | −3.38 | −8.88 | −3.28 | −8.08 | −0.04 | −4.73 |
| trial 78 (adaptive_step only) | 11 | −3.54 | −9.21 | −3.05 | −8.35 | −0.19 | **−4.87** |
| noas trial 189 (cost diversity only) | 208 | −2.06 | −8.56 | −8.08 | 0.98 | −0.05 | −3.55 |
| control 2 (div-none trial 95) | 214 | −2.38 | −8.51 | −7.33 | 1.41 | 0.53 | −3.26 |
| GAdapt default | 64 | −2.28 | −3.57 | −2.55 | 2.63 | −0.04 | −1.16 |

The best pair (101) is 0.14 behind trial 78 and worse on 4 of 5 functions; its Griewank gain over 78 is small (−3.28 vs −3.05) and far
from the large-population configurations (−7.3 to −8.1). Conclusion: adding cost diversity to adaptive_step does not help; the Griewank
advantage belongs to the large population, which adaptive_step does not use. trial 78 stays the non-separable winner.

### Traces of the parent and columnar diversity measures (2026-12-26; skill improve-diversity-measures)

`.claude/skills/improve-diversity-measures/scripts/trace.py`, 1-2 runs per function, seed offset 555555:
- Non-separable trial 78 (population 11) and separable trial 303 (population 14): all three measures (columnar, parent structural, parent
  cost) fall below 0.01 within the first 1 % of the budget; parent structural diversity is exactly 0 for every candidate solution after
  10 % (Griewank) or 50 % (Rastrigin). Both make 1-2 offspring per generation and mutate 94-100 % of them, so the parent diversity selection
  has no choice to make: this explains its neutral ablations.
- Rotated trial 90 (population 185, about 60 offspring per generation, 75-78 % mutated): columnar diversity falls below 0.01 at about 20 %
  of the budget; the saturation resets make it jump back.
- Alternative measures (`scripts/measures.py`: columnar_linear, columnar_lookback, parent_structural_spread, parent_cost_rank) are not
  compared yet (`scripts/compare.py`; a 1-run smoke test only).

### GAdapt 0.6.11 retune (full7-0611; started 2026-12-27)

The user's request: retune GAdapt for the three 20-variable groups with the options of 0.6.11, including
number_of_mutation_candidate_solutions, starting from the current winners ("happy paths"). The user's choices: the base space is full7
(not full8), adaptive_step is allowed and at least one diversity rule is required (the rule of full6). gadapt 0.6.11 from PyPI is
vendored in `vendor/gadapt-0.6.11` (the same code as the library repository at 19c4d2b; the wheel has CRLF line endings).

The space `full7-0611` (`gadapt_hpo/search_space.py`) is full7 with:
- number_of_mutation_candidate_solutions (int 1-128, log) instead of the percentage. A configuration of another space is converted to the
  number GAdapt makes of its percentage (`mutation_candidates_from_percentage`, checked against GAOptions of 0.6.11 in the tests). Without
  the lookback it must be at most the kept candidate solutions minus the immigration (`full7_0611_violation`: penalty, not run);
- pmr_lookback + population_mutation_rate_diversity_lookback (1-100, log), only with a diversity rule in population_mutation_rate;
- pmr_cost_decades + population_mutation_rate_cost_decades (2-64, log), only with cost_diversity in the rate and without the lookback.

Warm starts (`campaign_20d_2000.json`, "gadapt_0611"): each winner as it is, with lookback 20 and the number raised to 2x its offspring
(at most 128; README: the lookback mutates fewer, so the best bound is higher), and with 16 cost decades and the number at its limit
(README: 16 decades with 100 %); a variant only where the rate has the rule it needs.

| Group | Winners | Warm starts | Extra in the validation |
|---|---|---|---|
| Separable | dvdiv 303, dvdiv 245, 196 | 9 | dvdiv trial 303 (current `_20d`) |
| Non-separable | 067 trial 78, 067 trial 1, noas 189 (189 has no diversity rule in its rate: as it is only) | 7 | 067 trial 78 (current `_20d`) |
| Rotated | 067 trial 91, 0610 trial 90 without its learned coordinates (not in full7), noas 226 (91 and 90 have no cost_diversity in the rate: no decades variant) | 7 | 0610 trial 90 (current `_20d`, with learned coordinates) |

The extras run with 0.6.11, whose parent diversity fixes change configurations with parent_diversity selection (303, 245, 78, 1, 226).
Run: `campaign.py tune gadapt_0611` (resume: the same command).

Results (finished 2026-12-28; validation: 10 fresh runs per function, lower is better; the warm starts are trials 1.. in the order of
the table above: each winner as it is, with the lookback, with the decades):

| Group | Baseline | top1 | top2 | top3 | Current `_20d` winner under 0.6.11 |
|---|---|---|---|---|---|
| Separable | -4.440 | trial 1 (= 303 as it is) -9.007 | trial 122 -8.803 | trial 115 -8.975 | dvdiv 303: -9.007 |
| Non-separable | -1.183 | trial 128 -4.592 | trial 4 (= 067 trial 1 as it is) -4.673 | trial 79 -4.595 | 067 trial 78: -4.869 |
| Rotated | -0.026 | trial 115 -1.861 | trial 76 -2.445 | trial 118 -1.775 | 0610 trial 90 (learned coordinates): -3.660 |

- No new option wins a group; the `_20d` configurations stay as they are. 0.6.11's parent diversity fixes do not hurt the current
  winners: 303 -9.007 (as before), 78 -4.869 (-4.87 before), 90 -3.660 (-3.51 before, other seeds).
- The search uses the new options: separable top 20 (optimization scores) 17 with the lookback (top2/top3: lookback 91-95, cost
  diversity + random, but -8.8/-9.0 vs -9.007); non-separable top 20: 15 with cost decades (4.9-5.6; trials 128 and 79, small
  populations 5-7, 1-2 mutation candidates), but they score -5.13/-5.05 in the optimization and -4.59/-4.60 validated (optimization seeds
  overfitted); rotated top 20: 18 with the lookback (11-85) and the columnar rate, populations 95-134 and 60-127 mutation candidates,
  which only works with the lookback (the number may exceed the kept minus immigration).
- Rotated is limited by full7: without learned coordinates the best is -2.45 against -3.66 for trial 90. A rotated study on full8 + the
  0.6.11 options (trial 90 with the lookback as warm start) is the open question.

Why the diversity-driven number of mutated candidate solutions does not help (analysis 2026-12-28; traces of every generation with
gadapt 0.6.11, scratchpad scripts `trace_pmr.py`, `constant_all.py`, `sep_rules.py`, not kept in the repository):
- GAdapt mutates only the current offspring (`_get_unallocated_candidate_solutions`), so the number in effect is min(number, offspring).
  The winners are steady-state GAs: number_of_crossover_parents = max(2, round(elites x crossover_parents_ratio)) gives 2 offspring per
  generation for 303 (pop 14, 20 000 generations) and 1 for 78 and 128 (40 000 generations); rotated winners have 28-60. With 1-2
  offspring the number can only say "mutate this child or not".
- Measured against the first population the rate is 1.0 after the first quarter of a run (cost and columnar diversity fall by orders of
  magnitude early), and the number is at least the offspring, so the diversity rule is the constant "mutate every offspring". The
  composed rate picks one rule per generation at random (all winners have random + strict as well), so it drives a third of them.
- The lookback measures how fast the diversity falls, not how low it is: during steady convergence the ratio is about constant and at
  stagnation it goes to 1, so the rate goes to 0 (303 with lookback 20: rate 0.39 -> 0.00 by the last quarter; 78 on Griewank: 0 from the
  second quarter). It mutates less exactly when the search is stuck. Cost decades start at 0 and mutate fewer offspring early, which
  the area score punishes. In the paired warm starts the lookback is worse in 7 of 8 pairs and the decades in 5 of 5.
- Where the lookback ranks high (rotated top 20: 18; trial 76) it is a way past the kept-minus-immigration limit: trial 76 has number 127
  and 28 offspring, so it mutates 26.7-27.4 of 28 per generation, the rule hardly matters.
- Constant "mutate every offspring" (strict only), same seeds, 10 runs: 78 -4.599 -> -4.807, 128 -4.825 -> -4.570, rotated trial 1
  -2.520 -> -2.406, trial 76 -2.070 -> -2.306: within the seed noise (about +-0.25; trial 76 validated -2.445 on other seeds), so the
  diversity rule adds nothing there. Separable 303 is the exception: -8.980 -> -7.064, all on high-conditioned elliptic (-8.53 -> -0.95):
  it needs some unmutated crossover children. The rule sets of 303: random only -8.962, random + strict -8.979, cost + random -8.998,
  cost diversity only -7.614 (elliptic -1.82). The random number, not the cost diversity, leaves those children unmutated.

### Controlled test of the rate rules: population size and stagnating functions (2026-12-28; `analysis/rate_rules/`)

Question: with many offspring per generation, does setting the mutated share from diversity help? Only the rate rule changes. Each base fixes the
population, elitism, parents, immigration and a random mutation selection, with the limit equal to the offspring count:
B32 (baseline, population 32, 16 offspring), B128 (population 128, 64 offspring), T254 (rotated warm-start trial 5, population 254, 60 offspring).

There are 15 arms: constants 10/25/50/75/100 %, random, cost and columnar against the first population, cost decades 8/16, cost and columnar
lookback 5/20, and `stag` (patched, not GAdapt: s/(s+10) of the offspring, s = generations without improvement).

There are 4 groups. Besides the three 20D groups, a "stagnating" group: BBOB f7, f20, f21, f22, f24. A probe showed GAdapt stuck there for
45-100 % of a 40,000-evaluation run; f16 and f23 were left out as rugged rather than deceptive. 10 runs per function, same seeds for every arm;
11,250 runs, 0 errors. "Matched" = the constants interpolated at the arm's own share in the same run, so it measures the timing, not the amount.

- **The best amount depends on the base, not on the group.** The best constant is 75-100 % in B32 and B128, but 10-25 % in T254 (more immigrants
  and elites). For example, rotated: B32 100 % -0.065, T254 10 % -2.199, where 100 % gives -0.224. No single constant is right everywhere:
  the mean regret against the best constant is const50 +0.21, const75 +0.30, const25 +0.44.
- **The timing almost never helps.** Pooled over 750 paired runs per rule, against the matched constant:

  | Rule | Difference | p | Runs better |
  |---|---|---|---|
  | costlb5 | -0.09 | 0.0003 | 52 % |
  | costlb20 | -0.09 | 0.0002 | 53 % |
  | collb20 | -0.07 | 6e-6 | 53 % |
  | cdec16 | -0.06 | 0.45 | |
  | random | -0.11 | 0.19 | |
  | collb5 | +0.01 | | |
  | columnar | +0.06 | | |
  | cdec8 | +0.08 | 2e-9 | |
  | cost | +0.10 | 0.0007 | |
  | stag | +0.32 | 2e-27 | 25 % |

  The lookback is better by about 0.1 order, which is small next to the seed noise and to the choice of amount. Mutating more after a stall
  (`stag`) is clearly worse.
- **Against the best constant, one significant gain in 12 cells:** collb20, non-separable T254, -0.18 (p 0.009). costlb5 separable T254 -0.21
  (p 0.2) and random stagnating B32 -0.31 (p 0.19) are not significant.
- **Robustness is where the rules help.** Mean regret over the 12 cells (worst cell in brackets): random +0.10 (+0.43), collb20 +0.10 (+0.45),
  const50 +0.21 (+0.42), collb5 +0.22, cdec16 +0.29, const75 +0.30 (+1.18), costlb20 +0.36, costlb5 +0.41, cdec8 +0.45, cost +0.60 (+1.98),
  columnar +0.81 (+3.42), stag +1.20. collb20 (a diversity rule) and random follow the best amount across bases better than any fixed share.
  The cost and columnar rules against the first population saturate at 90-100 % and lose badly in T254.
- **Shares over the run (quarters):**
  - Cost and columnar rules: reach 90-100 % from Q2.
  - Cost decades: rise (cdec8 B32 separable 56→99 %).
  - Cost lookback in B32: falls to zero (31→0 % separable), because the cost range stops shrinking.
  - Columnar lookback in B32: rises (40→91 %).
  - In B128 and T254 both lookbacks stay roughly flat (15-50 %). The larger population keeps changing relative to K generations ago, and that is
    where the lookback comes closest to the best constant.
- **Stagnating functions do not respond to the rate.** All constants lie within 0.25-0.3 of each other in every base (B32 0.74-0.98,
  T254 0.33-0.63), and no rule differs significantly from the best constant except `stag` (worse). Escaping distant local minima is not
  a matter of how many offspring are mutated.
- **Conclusion for the research goal:** choosing the amount of mutation is what matters (up to 2.9 orders on separable B32/B128), and a
  diversity rate does not beat a tuned constant. A larger population and more parents do not change this; the lookback gains about 0.1–0.3
  there. The defensible claim is robustness: the columnar lookback (20) stays near the best amount without tuning, about as well as the
  random rate and better than any fixed share. The best constant was chosen on the same runs, so its regrets are slightly optimistic for the constants.

### Diversity measures: rate, selection and step (2026-12-26)

Can better parent / columnar / cost diversity measures, or another use of them, help convergence? `analysis/diversity_usage/` (gadapt 0.6.10,
20 variables, 40,000 evaluations). Diff in mean log10 area gap, mean over the configurations; below 0 = better. Six configurations were used for
screening, five others only in the confirmation (90 paired runs per rule on each set, new seeds). "Share" = mutated share of the offspring, limit 100 %.

- **Two defects of parent diversity in the library** (0.6.10): (1) without a `cost_diversity` option the parent cost diversity is NaN for every offspring
  (`_get_population_updater` does not cover `parent_diversity`); this holds for the `div-only-parent-selection+as` studies. (2) The structural diversity is
  rounded to 8 decimals, so late in a run up to 91 % of the offspring count as "identical parents" (truly identical: ~0 % outside the default operators) and
  `must_mutate_for_same_parents` mutates them past the limit. Fixing both changed no result measurably (three configurations, 15-30 runs each, p >= 0.09).
- **Cost diversity is a range**: `average_difference` of sorted costs is (max - min) / (n - 1).
- **How many are mutated**: the best constant share is 25-50 %; 0 % and 100 % are much worse. The library's rule reaches its limit early (74-89 % mutated on
  average). Counting the cost range in decades (rate = decades lost since the first population / 16) beats it: -0.66 on the five unseen configurations
  (p = 0.0008), -1.78 on the others. But against a constant share equal to its own average in the same runs: -0.07 (95 % -0.34 to +0.18, p = 0.2). So the gain is
  the smaller amount of mutation, **not the timing**. Untuned, it is about as good as the tuned configurations (+0.12, -0.24 to +0.46), like a constant 50 % (+0.13).
- **Which ones are mutated**: similar parents first, on top of the decades rate: +0.34 (+0.07 to +0.65; Wilcoxon p = 0.39), no gain. A probability per offspring from the
  parents' distance / the population's spread against its matched constant: +0.15 (-0.16 to +0.49). In the coin-flip experiment, structurally similar parents gain more from mutation
  in the default operators and pmrcol_as_non (+7 to +10 points), not in the other nine configurations; parents of similar *cost* gain less in all 12, so the two halves of
  "parent_diversity" work against each other.
- **Step**: a mutated offspring beats its better parent in 25 % of the cases early and 0.1 % late with a fixed step, 10-20 % with adaptive_step: this is why only the diversity
  of the variable mutation pays off. The parents' distance or the population's spread as the step (ten variants) did not beat the cost diversity step (+0.29 to +1.78, screen only).
- **In the library since (not released, 2026-12-26)**: the NaN is fixed; the rounding is replaced by an explicit tolerance of 5e-9; `population_mutation_rate_cost_decades` is a new opt-in.
  Two corrections from its benchmark (new seeds): (1) in the *default* options the forced mutation of (nearly) identical parents helps: without it +0.47 separable (p = 0.00005), +0.08
  non-separable (p = 0.003); with exactly identical parents only +0.37 / +0.11. This is the one positive result for parent diversity. (2) The decades rate against the tuned configurations:
  +0.51 (+0.16 to +0.88), so not "about as good"; against the usual rate with a limit of 100 %: -0.95 (-1.30 to -0.58).
- **Type of the variable mutation chosen by its history of success (adaptive operator selection, 2026-12-26): no gain; the library is unchanged.** Prototype as a run-time patch, one type per
  offspring, probability matching over the last 50 x K offspring, minimum share 0.2 / K. Four types (random, variable_columnar_diversity, cost_diversity, adaptive_step), 10 configurations
  (5 of them not used in the screen), new seeds, 240 pairs, mean log10 area gap (95 % interval, negative = better), reward = improvement relative to the cost range of the survivors:
  against the uniform choice per offspring +0.03 (-0.24 to +0.30); against a fixed mix with the same average shares per configuration and function +0.21 (-0.06 to +0.48);
  against `adaptive_step` alone +0.22 (-0.04 to +0.52); against the library's uniform choice per value -0.21 (-0.52 to +0.10).
  Against the uniform choice per offspring it is better on Schwefel 1.2 (-1.07) and Ackley (-0.65) and much worse on Rastrigin (+1.88: small steps succeed often, so the run stays in a local minimum).
  Better than the library's choice from the same four types: the fixed mix -0.41 (-0.74 to -0.09) and `adaptive_step` alone -0.43 (-0.72 to -0.12); so `adaptive_step` alone is the simple choice.
  In the screen (50 pairs) the reward (success rate, improvement, rank) made no clear difference, and with only cost_diversity + random learning did not help either (+0.34 to +0.38 against the library, not significant).
  Not tested: another window or minimum share.
- **The same with a reward for diversity (2026-12-26): no gain.** Reward = improvement plus the distance of the offspring to the nearest survivor (idea: Maturana & Saubion 2008, Compass). Four rules screened;
  the best one gives diversity more weight the longer the minimal cost stagnates (`cst`). Confirmed on the 10 configurations and seeds above, which were not used to choose it (220 pairs): against its own average shares as
  a fixed mix +0.01 (-0.20 to +0.25), the uniform choice per offspring -0.04 (-0.28 to +0.19), `adaptive_step` alone +0.16 (-0.07 to +0.41). It repairs the loss of the improvement reward on Rastrigin (-1.28), not more.
- **Share of the learned coordinates learned from the success rate (2026-12-26): no gain over a fixed share.** Share 0.1 to 0.9, last 100 mutated offspring, 10 configurations (5 unseen), new seeds, 195 pairs:
  against a fixed 0.75 -0.05 (-0.38 to +0.26), 0.5 +0.06 (-0.26 to +0.38), its own average share +0.05 (-0.32 to +0.41). The screen (2 seeds) had suggested a small gain.
- **The learned coordinates themselves help configurations that do not use them, mainly the default options.** `learned_coordinates_probability` 0.5 against 0, 9 configurations, new seeds, 165 pairs:
  -0.99 (-1.35 to -0.62); by configuration: default non-separable -5.28, default separable -1.55, the 7 tuned ones on average only -0.29 (median -0.01, p = 0.025; sep303 +0.57).
  Default options, median final gap of 5 seeds, 0 -> 0.5: Rosenbrock 2e-2 -> 9e-9, Schwefel 1.2 5e2 -> 3e-10, Ackley 2e-4 -> 2e-13, Levy 8e-8 -> 3e-26; Rastrigin 1.8e-5 -> 3.2e-5 (better in 1 of 5).
  0.75 is too much for the default options on Rastrigin (5.0) and the elliptic (13). Candidate for a new default; before that: other numbers of variables, small budgets, run time, and what to do with discrete variables (now an error).
- **Candidate defaults (2026-12-27; not a diversity measure): the learned coordinates 0.5 are clearly better than the current defaults, plain `adaptive_step` is not a good default** (but with `adaptive_step_min_success_rate` 0.05 it is, see the next entry). The library is unchanged.
  `analysis/diversity_usage/dflt.py`, 10 functions shifted and shifted + rotated, new seeds (5; 50 variables 3), 2,000 evaluations per variable, mean log10 area gap against the defaults (95 % interval):

  | Variables | learned coordinates 0.5 | adaptive_step | both |
  |---|---|---|---|
  | 2 | -1.64 (-2.04 to -1.24) | -0.52 (-0.85 to -0.19) | -1.43 (-1.74 to -1.11) |
  | 5 | -2.48 (-2.83 to -2.11) | -0.79 (-1.18 to -0.38) | -2.71 (-3.10 to -2.33) |
  | 10 | -2.17 (-2.43 to -1.89) | -1.02 (-1.36 to -0.69) | -2.07 (-2.30 to -1.81) |
  | 20 | -2.58 (-2.90 to -2.24) | -1.06 (-1.24 to -0.88) | -2.68 (-2.95 to -2.42) |
  | 50 | -2.68 (-2.82 to -2.54) | **+1.21** (+1.10 to +1.34) | -2.34 (-2.56 to -2.11) |

  Not worse on average at 5 to 25 % of the budget. Weak points of the learned coordinates (median final gap): shifted Rastrigin 50 variables 1e-3 -> 8, 20 variables 2e-5 -> 1e-4; elliptic 50 variables
  1e1 -> 6e1; Griewank 2 variables 9e-9 -> 7e-3; the rotated multimodal functions stay about the same.
  With the normal exit rules (5 and 20 variables, final gap, cap of 5,000 evaluations per variable): -2.5 to -3.3 for 1.4 to 1.9 times as many evaluations (median). `adaptive_step`: 50 % of the 20-variable runs
  hit the cap instead of 15 % (tiny improvements keep resetting the exit count). Stepped variables (100 steps): `adaptive_step` makes no difference; the learned coordinates give a `ValueError` there.
  Process time at 10,000 evaluations: +30 / 23 / 8 / 6 % with 5 / 10 / 20 / 50 variables (cheap cost functions, 4 pairs each).
- **Spread-scaled step (2026-12-27): better than the default steps, but no advantage of the diversity; the library is unchanged.** `analysis/diversity_usage/spr.py`: width of the step = m x spread of the variable
  (standard deviation of the survivors / range), m learned per variable with the success rule of adaptive_step (`vs`). Mean log10 area gap, 95 % interval, negative = better.
  - 20 variables, 10 configurations (5 not used in the screen), 220 pairs: against plain adaptive_step +0.35 (+0.18 to +0.54), so worse; against cost_diversity + random -0.38 (-0.54 to -0.22).
    Plain adaptive_step against cost_diversity + random: -0.74 (-0.91 to -0.57). A small gain in the screen (-0.23) was not confirmed.
  - Spreads shuffled between the variables (`vp`): the same as the real ones everywhere (+0.36 instead of +0.35; at 50 variables -1.80 instead of -1.77), so which variable is spread widely does not matter.
  - m kept within 0.05 to 3 (the spread must supply the scale): about +4 orders, much worse. Small steps make the spread small and the search collapses. One m for all variables: worse, too.
  - Default options, 50 variables, against the default step (30 pairs per round, two rounds with different seeds): `vs` -1.77 and -2.11, plain adaptive_step +1.52 and +1.65. Random variation of the width (x 10^N(0, 1 or 2)) and
    the mean spread do not reproduce the gain (+1.5 to +1.6). Plain adaptive_step fails there because only ~10 % of the steps succeed, below its target of 20 %, so the widths shrink to the minimum.
  - A lower success target repairs that, without the spread: `adaptive_step_min_success_rate` 0.05 -3.59 and -3.00 at 50 variables, -2.46 at 20; against `vs` -0.89 (-1.61 to -0.17) at 50 and -0.16 (-0.67 to +0.32) at 20.
  - **That option does not work because of diversity.** Against a constant target of 5 % (`con05`, no diversity): +0.03 (-0.05 to +0.11) at 20 variables, -0.23 (-0.60 to +0.14) at 50. The cost diversity relative to the
    first population falls to ~0 early, so the target is practically constant. With `adaptive_step_diversity_lookback` 50 (the target really follows the diversity) it fails at 50 variables (+1.64, like plain adaptive_step); at 20 it is as good.
  - Limits: 20 and 50 variables, shifted functions with the default options (rotated only in one of the 10 configurations); the comparisons at 50 variables were added after the 20-variable result; 5 % is the only low target tested.
- **Diversity relative to K generations ago for the mutation rate (2026-12-27, asked by the user): no gain.** Added to the library afterwards as the opt-in `population_mutation_rate_diversity_lookback` (default off; not released yet). `analysis/diversity_usage/rt.py` (`population_mutation_rate`; ratio = diversity now /
  K generations ago, for the cost and the columnar diversity). gadapt 0.6.10, 20 variables, 40,000 evaluations, mean log10 area gap, 95 % interval, negative = better. K = 0 is bit-identical to the library.
  - Default options, 30 pairs, share = 1 - ratio, against the first population: K 5 +0.24 (-0.05 to +0.50), 20 +0.23 (+0.07 to +0.39), 100 +0.19 (-0.14 to +0.42), 500 +0.02, 2,000 -0.02. The ratio is close to 1 while the search is steady, so
    a short K mutates about half as many offspring (28 % instead of 50 %). Alone, the cost diversity is worse at K 5 and 50 (+1.4, +1.3), the columnar one shows no clear difference. Reversed (share = ratio): up to +3.5.
  - Limit raised to all offspring, new seeds, 40 pairs, against the first-population rule with the same limit: K 5 +0.30 (+0.13 to +0.49), 20 +0.21 (-0.15 to +0.53), 100 +0.10 (+0.00 to +0.20), 500 -0.05 (-0.16 to +0.04).
    Against a constant share equal to its own average: +0.33 (-0.09 to +0.71), +0.26 (0.00 to +0.55), -0.01, -0.13 (-0.39 to +0.11). So the timing has no measurable benefit, as in the earlier test of the decades rule.
  - Tuned configurations, 1 run per function: K 20 and 200 median difference about 0. A hint in best_rot (-0.4 to -1.0) was not confirmed with 4 new seeds (+0.07 to +0.54, all intervals include 0).
  - **K tuned together with the upper bound `number_of_mutation_candidate_solutions` (`rt2.py`, asked by the user): still no gain over a tuned bound.** Default options, 16 offspring, 40 rules x bounds (2 to 32; the library allows 16), 30 runs each:
    a short K needs a higher bound (best 32 for K 5, 20 and 100; 12 for the first-population rule, K 500 and the constant number), so the comparisons above at the default bound of 8 were unfair to it. Best scores: K 20 -3.29, first population -3.04,
    constant 12 -3.40. New seeds, 80 pairs: K 20 with 32 against the first-population rule with 12: +0.09 (-0.12 to +0.32), with the default 8: -0.03 (-0.26 to +0.23), against a constant 11 (about the same share, 69 %): +0.20 (-0.04 to +0.41).
    K 100 with 32: -0.05 / -0.17 / +0.06. 50 variables, 30 pairs, K 20 with 32: +0.24 (-0.13 to +0.64) / 0.00 (-0.46 to +0.46) / +0.06 (-0.19 to +0.27).
  - Tuned configurations pmrcost_sep and pmrcost_non, 80 pairs, new seeds: K 20 with 4 x the tuned bound against the rule as tuned -0.12 (-0.40 to +0.11), against a constant number with the same share (16 %) -0.04 (-0.35 to +0.27).
    **Less sensitive to a bound that is too high:** with 4 x the tuned bound the first-population rule loses 1.27 (+1.04 to +1.46), K 20 nothing; K 20 against it at that bound -1.40 (-1.66 to -1.13). Nearly all of it in pmrcost_non (-2.51, pmrcost_sep -0.28).
    The reason is the smaller mutated share (17 % instead of 48 %): the constant number with that share is as good. Same finding as for the decades rule: it repairs a bound that is too high, it does not replace tuning it.
  - Limits: 20 variables, 50 only for the default options; two tuned configurations in the joint tuning; only K 20 and 200 there; the other options were not tuned again.
  - Side result (`lb.py`, 20 pairs, one screen, default options with adaptive_step alone): the same reference in the success target against a constant 5 % target: cost diversity K 5 -0.25 (-0.44 to -0.07), 20 -0.46 (-0.96 to +0.02),
    100 and 500 about 0; one target per variable by its columnar diversity: -0.17 to +0.26. Not confirmed on new seeds, not run at 50 variables (stopped). In the step width, the variable selection and the number of mutated variables: +0.04 to +0.27, no gain.
- **Diversity relative to K generations ago for the success target of adaptive_step (2026-12-28, asked by the user): no gain over a constant target; the level of the target is what matters.** `analysis/diversity_usage/tg.py`: adaptive_step as
  the only mutator, default options otherwise, 2,000 evaluations per variable, mean log10 area gap, 95 % interval, negative = better. The target moves between a low rate (converging) and a high rate (steady diversity; fixed at 20 % in the library).
  K was tuned together with both rates (K 5, 20, 100, 500; 1 or 5 % to 10 or 20 %; constant targets of 1 to 20 % tuned the same way), then the best settings were compared on new seeds (80 pairs at 20 variables, 60 at 10 and 50).
  - 20 variables: the best in the tuning, cost diversity K 20 with 1-10 % (-0.45 against the best constant, not significant), was not confirmed: +0.13 (-0.23 to +0.53) against a constant 7 % (about its own mean). K 5 with 5-20 %: -0.08 (-0.36 to +0.18)
    against 7 %, -0.09 against 10 %, -0.17 (-0.51 to +0.17) against 15 %. All settings lie within 0.35 orders there.
  - 50 variables: the high rate of 20 % caused the failure of the lookback (score -0.1). With 1-10 % it works (-3.7 to -4.0), but it is still +1.48 (+0.82 to +2.07) worse than a constant 5 %, +0.44 (0.00 to +0.86) worse than 7 %. K 500 with 1-10 %: +0.41
    (-0.12 to +0.93) against 5 %. Constant 2 / 3 / 7 % against 5 %: +0.95 / +0.56 / +1.03; 10 % collapsed in the tuning (+4.0 against 2 %).
  - Direction: K 20 with 1-10 % inverted (high while converging) is the same at 20 variables (+0.13, -0.22 to +0.51) and 1.40 (0.74 to 2.03) better at 50, where its mean target is lower. So the level explains the difference, not the diversity.
  - Columnar diversity, one target per variable, K 5 with 5-20 %: +0.16 (0.00 to +0.36) against 7 %; with the values shuffled between the variables -0.03, so the right variable is no advantage (real against shuffled +0.19, +0.05 to +0.37).
  - The library's option (first population, 5-20 %) against a constant 5 %: -0.02 (-0.25 to +0.22) at 20, +0.10 (-0.54 to +0.77) at 50, -0.06 at 10 variables.
  - Constant targets: 10 variables 15 % is best (-0.33 against 5 %), 20 variables 7 to 15 % (-0.13 to -0.23 against 5 %), 50 variables 5 %. The best target falls with the number of variables; 5 % is the safe choice of those tested.
  - Four configurations tuned with adaptive_step (2 seeds, 60 pairs): their usual 20 % is as good as or better than every other target (+0.25 to +2.01), best_rot no significant difference. A target of 1.27 % (tuned for best_rot) is bad for the other three.
  - Limits: shifted functions for the default options; a separate tuning per number of variables was not done for K beyond 20 and 50; K 5 was not run at 50 variables.
- Limits: intervals of about +-0.3 orders, so smaller effects are not excluded; every configuration was tuned for the old measures; 2-3 runs per function and configuration.

## 2-variable campaign (2,000 evaluations per variable = 4,000 evaluations; started 2026-12-21)

The user's rules: tune GAdapt (at least one diversity rule, no adaptive_step: space `full6-noas`, strategy `gadapt_noas`, gadapt
0.6.7), CMA-ES, SciPy DE, PyGAD random and adaptive (blend allowed, as at 20 variables) for 2 variables; separable first and commit, then
non-separable and commit, then rotated and commit. Depth as at 20 variables (the user chose it over a 4x deeper variant that would have
taken 12-18 h): the same trials, runs per function (8/8/4), top 3 validated with 10 runs. Run:
`campaign.py tune gadapt_noas cmaes scipy_de --dimensions 2 --groups G` then `campaign.py tune pygad_random pygad_adaptive --blend
--dimensions 2 --groups G`. Warm starts (campaign_2d_2000.json, built from the 20-variable validation files): the validated 20-variable
top 3 (GAdapt: the best five without adaptive_step from all 20-variable GAdapt studies) plus what auto chose for 2 variables before.
Extras: the applied 20-variable config, the config auto chose for 2 variables before (for non-separable and rotated: the exact
experiments file; for CMA-ES there auto uses the common settings, which are the baseline), library defaults (CMA-ES, DE). The
`_2d` files are written by `.claude/skills/apply-tuned-config/scripts/write_2d_config.py` from a spec of hand-written readings.
A group takes about 30 min for all five algorithms.

| Group | Status | gadapt_experiments |
|---|---|---|
| Separable | done 2026-12-21 | commit 72bdc78 |
| Non-separable | done 2026-12-22 | commit c1f0e4f |
| Rotated | done 2026-12-22 | commit 8a9649e |

Separable (validated mean log10 area gap; auto before / 20-variable config -> new):

| Algorithm | Winner | Result |
|---|---|---|
| GAdapt | trial 206 (pop 22; pmr cost, pms parent_diversity, dv columnar+cost) | -9.17 / -9.26 -> -9.36 |
| CMA-ES | trial 56 (pop 10, sigma 0.29) | -7.54 / -8.58 -> -8.92; library default (pop 12, 0.3) -9.09: no evidence |
| SciPy DE | trial 133 (popsize 3, currenttobest1bin) | -1.85 / -1.62 -> -9.20 (popsize 1 fails at 2 variables) |
| PyGAD random | trial 179 (pop 30, blend 0.72) | -8.66 / -8.49 -> -9.00 |
| PyGAD adaptive | trial 167 (pop 24, blend 0.90) | -8.26 / -8.07 -> -8.48, weak |

Non-separable (Rosenbrock, Griewank and Expanded Schaffer F6 are unsolved in most runs by most configurations; their means decide):

| Algorithm | Winner | Result |
|---|---|---|
| GAdapt | trial 122 (pop 101, BLX 1.29; pmr cost+columnar, pms parent_diversity, csr/csm/dv columnar) | -5.15 / -4.92 -> -6.03 |
| CMA-ES | trial 66 (pop 12, sigma 0.44) | -6.21 (common settings = auto) / -6.53 -> -6.86, weak (Griewank) |
| SciPy DE | trial 39 (popsize 5, currenttobest1bin) | -4.85 / -3.89 -> -8.27 (SciPy defaults -7.59) |
| PyGAD random | trial 144 (pop 71, blend 0.57) | -5.64 / -5.74 -> -5.86, no evidence (all -5.6 to -5.9) |
| PyGAD adaptive | trial 56 (pop 30, blend 1.0) | -5.17 / -4.95 -> -5.31, weak |

Rotated (all ten functions, shifted and rotated; the rotated High-Conditioned Elliptic is solved only by DE and CMA-ES):

| Algorithm | Winner | Result |
|---|---|---|
| GAdapt | trial 224 (pop 112; pms parent_diversity, dv cost_diversity, pmr strict only) | -5.77 / -5.45 -> -6.36 (9 of 10 functions better than auto before) |
| CMA-ES | trial 85 (pop 8, sigma 0.48) | -7.43 (common settings = auto) / -7.64 -> -7.91; library default -7.73 |
| SciPy DE | trial 38 (popsize 12, rand1exp, recombination 0.95) | -4.03 / -7.50 -> -8.52 (SciPy defaults -7.62) |
| PyGAD random | trial 162 (pop 137, blend 0.072) | -5.94 / -5.53 -> -6.29, weak |
| PyGAD adaptive | trial 158 (pop 48, blend 0.42) | -4.86 / -5.22 -> -5.76 |

The 2-variable campaign is complete: every algorithm has separable_functions_2d, non_separable_functions_2d and rotated_functions_2d.

Smoke runs of the `_2d` files need at least ~500 evaluations per variable: with 50, PyGAD's population of 71 exceeds the budget of 100
evaluations (a RuntimeError of the budget check, not a fault of the configuration).

Note: the separable "auto before" extra of SciPy DE is the earlier 50-variable winner, not exactly separable_functions.py (same
popsize 1 and strategy); the non-separable and rotated extras were rebuilt from the experiments files before those studies validated.

## GAdapt on the rotated BBOB functions (20 variables, 2,000 evaluations per variable; started 2026-12-23)

Asked by the user: optimize GAdapt for the rotated functions at 20 variables with the BBOB library (coco-experiment 2.8.4, as in
gadapt_experiments). Run: `campaign.py tune gadapt_bbob`; study `gadapt-bbob-rotated-20d-2000-none-area`. GAdapt only, gadapt 0.6.7,
space full6, area scoring, 250 trials (40 random), top 5 validated.

- Functions: the 17 BBOB functions whose variables are all coupled by a rotation: f6, f7, f9-f19, f21-f24. f1-f5 are separable; f8
  Rosenbrock and f20 Schwefel are not rotated (only neighbouring variables interact; checked numerically, a test covers it).
- Instances: a trial makes 4 runs per function (BBOB instances 101-104), the validation 10 (101-110). The instances 1-15, which
  bbob_experiment.py reports, stay unseen: `analysis/bbob/holdout.py` tests the validated winner on them against the current files.
- Raw BBOB costs: f_opt differs per instance and is not subtracted, since the cost diversity rules may react to the scale of the costs.
- Warm starts: gadapt-067 rotated trials 91, 119, 72; gadapt-067 non-separable 78, 245; the 10,000/variable rotated trial 71; div-all 115.
  Extras: the current rotated and non-separable `_20d` files (trials 91 and 78).
- full6 counts adaptive_step as a diversity rule: check that the winner has another one before applying it.
- Scores are not comparable with the other rotated group (other functions).

Status: finished 2026-12-23 (250 trials, validated, held-out test). Not applied to gadapt_experiments: no difference from the current
rotated `_20d` file was found. Mean log10 area gap over the 17 functions, lower is better:

| Configuration | Validation (101-110) | Held out (1-15) | Winner better / worse, held out | Holm p, held out |
|---|---|---|---|---|
| Winner (trial 149) | 0.311 | 0.433 | | |
| Current rotated `_20d` (gadapt-067 trial 91) | 0.337 | 0.471 | 8 / 9 | 1.00 |
| Current non-separable `_20d` (gadapt-067 trial 78) | 0.603 | 0.588 | 11 / 6 | 0.57 |
| Baseline | 0.777 | not run | | |

- Winner minus current rotated, held out: -0.038, 95% bootstrap interval over the instances -0.18 to +0.10. Its search score was 0.188.
- The winner has a genuine diversity rule (pmr_columnar), like trial 91, and is close to it otherwise: population 82 instead of 111,
  1.8% of the variables mutated instead of 5%, saturation reset at 50 instead of 2,078.
- In both the validation and the held-out test the non-separable file is better than the two rotated configurations on f6, f9, f10 and
  f14 and worse on f7, f11, f13, f15, f17, f18, f19 and f24. One configuration for all 17 functions is a compromise between the two kinds.

## GAdapt 0.6.9 with three mandatory adaptive steps on the rotated BBOB functions (space as3; started 2026-12-25)

gadapt 0.6.9 (vendored; also in gadapt_experiments' requirements.txt) adds "adaptive_step" to candidate_solution_mutation_rate: a candidate
solution that beat its better parent remembers how many of its decision variables were mutated and its offspring mutate as many; after 5
failures in a row, or without a success yet, the number is random, with a chance proportional to 1/k^2. It learns from success, so it is not a
diversity rule, and it does not need the adaptive_step mutator. Without it seeded runs of trial 149, trial 91 and trial 78 are identical on
0.6.7 and 0.6.9 (one function, 10,000 evaluations).

Asked by the user: retune with adaptive_step mandatory in candidate_solution_mutation_rate, candidate_solution_mutation_selection and
decision_variable_mutation; other values may be combined with it; diversity rules allowed, not required; one configuration for the 17
functions; 8 runs per function and trial; the diversity-driven target of adaptive_step (min_success_rate, lookback of 0.6.8) in the search.
Run: `campaign.py tune gadapt_bbob_as3`; study `gadapt-bbob-as3-rotated-20d-2000-none-area`; 250 trials (40 random), top 5 validated.

- percentage_of_mutation_decision_variables is 10-100% here: the best trials of the full6 BBOB study use a limit of 1 of 20 variables, with
  which the adaptive_step rate can only mutate exactly 1. The space can therefore not contain those configurations.
- Trials use the BBOB instances 101-108, the validation 101-110. Held-out test on 201-230 (1-15 were used for the full6 study):
  `PYTHONPATH=vendor/gadapt-0.6.9:. .venv/bin/python analysis/bbob/holdout.py as3`.
- Warm starts: trials 91, 149, 188, 50 and 78 with the three adaptive steps; trial 149 also with the selection on its own, with random in the
  rate, with the diversity target 0.05, and with the target and a lookback of 50. The baseline (trial 0) is the gadapt default with the three
  adaptive steps. Extras: trials 91 and 78 (the current `_20d` files) and 149, unchanged.
- Screening before the study (4 runs per function): the options switched on in trials 91 and 149 changed the score by -0.42 to +0.18, nearly
  all of it from f21; without f21 by -0.02 to +0.07. No evidence that they help or hurt.
- Search scores are not comparable with the full6 BBOB study (8 runs instead of 4).

Status: finished 2026-12-25 (250 trials, validated, held-out test, ablation, test in the current file). Not applied to
gadapt_experiments; recommendation: keep the current rotated `_20d` file (see the last test).
Later (2026-12-25, on another computer) the rotated `_20d` file was replaced by trial 90 of the full8 study (gadapt 0.6.10, see the
full8 section above); the comparisons in this section and the previous one are with trial 91, the file before it.
Mean log10 area gap over the 17 functions, lower is better; differences are winner minus the other, with a 95% bootstrap interval over the
30 instances:

| Configuration | Validation (101-110) | Held out (201-230) | Winner's difference, held out | Better / worse | Holm p |
|---|---|---|---|---|---|
| Winner (trial 236; the best of the top 5 in the validation) | 0.125 | 0.192 | | | |
| Previous BBOB winner (gadapt-bbob trial 149) | 0.311 | 0.336 | -0.143 (-0.267 to -0.021) | 9 / 8 | 0.26 |
| Current rotated `_20d` (gadapt-067 trial 91) | 0.337 | 0.354 | -0.162 (-0.279 to -0.042) | 9 / 8 | 0.49 |
| Current non-separable `_20d` (gadapt-067 trial 78) | 0.603 | 0.734 | -0.542 (-0.653 to -0.438) | 13 / 4 | 0.05 |
| Baseline | 0.777 | not run | | | |

- Against the current rotated file two functions dominate: f6 (-4.39) and f21 (+2.82; gap below 1e-4 in 2 of 30 runs instead of 12).
  Without f6 the difference is +0.103 (-0.015 to +0.224), without f6 and f21 -0.078 (-0.142 to -0.016). Per function (Wilcoxon over the
  instances, Holm over the 17) the winner is better on f6, f10, f14, f16, f19 and f23, worse on f11 and f15.
- The 10 best trials all use the adaptive_step rate alone (limit about 50-80%), the selection "random, adaptive_step", the diversity-driven
  target (min_success_rate about 0.013-0.018), the lookback, and pmr_columnar.

Ablation of the winner (`analysis/bbob/ablation_as3.py`, `results/bbob_rotated_as3_20d-2000_ablation.json`): one option changed, the same
instances and seeds, nothing tuned again. Difference = variant minus winner; above 0 the option helps:

| Change | Difference (95% interval) | f6 | Without f6 and f21 | Worse / better | Holm p |
|---|---|---|---|---|---|
| Rate: random, same limit (65.8%) | +0.462 (+0.353 to +0.573) | +5.55 | +0.174 | 15 / 2 | 0.016 |
| Rate: always 1 variable (random, limit 5%) | +0.055 (-0.041 to +0.162) | +0.16 | +0.030 | 10 / 7 | 0.58 |
| Selection: random only | -0.028 (-0.103 to +0.045) | -0.42 | +0.017 | 5 / 12 | 0.57 |
| Mutator and selection: random | +0.637 (+0.550 to +0.726) | +5.31 | +0.348 | 14 / 3 | 0.009 |
| No diversity target (and no lookback) | +0.327 (+0.230 to +0.417) | +4.17 | +0.159 | 15 / 2 | 0.023 |
| Target without lookback | +0.333 (+0.296 to +0.370) | +4.22 | +0.091 | 14 / 3 | 0.027 |
| No columnar mutation rate (pmr_columnar) | +0.031 (-0.077 to +0.130) | +0.14 | +0.024 | 10 / 7 | 0.57 |

- The adaptive_step rate is much better than a random number of variables with the same wide limit, but no difference was found from always
  mutating 1 variable. The adaptive_step selection shows no effect here.
- What helps is the adaptive_step mutator with the diversity-driven target and its lookback together, mostly on f6. That target follows the
  cost diversity, so it is evidence for a diversity-driven option. The genuine diversity rule pmr_columnar shows no clear effect here.
- No single option explains the loss on f21.

Test in the current rotated file (`analysis/bbob/target_in_current.py`, `results/rotated_20d-2000_target_in_current.json`): the current
configuration (gadapt-067 trial 91), the same with only the winner's target (0.0137) and lookback (117) added, and the winner; gadapt 0.6.9,
30 paired runs per function on new instances. "Added against current" was the comparison chosen before the run:

| Functions | Current | Current + target + lookback | Winner | Added - current | Winner - current |
|---|---|---|---|---|---|
| 17 rotated BBOB (301-330) | 0.358 | 0.349 | 0.139 | -0.010 (-0.059 to +0.042), 12 / 5 | -0.220 (-0.316 to -0.121), 10 / 7 |
| 10 of gadapt_experiments, shifted and rotated | -2.114 | -1.336 | -1.328 | +0.778 (+0.621 to +0.941), 6 / 4 | +0.786 (+0.631 to +0.937), 4 / 6 |

- The two options do not improve the current configuration on BBOB (f6 gets a little worse: +0.25) and make it worse on the project's own
  functions: Sphere, Ackley and Griewank reach 1e-8 in 0 of 30 runs instead of 30, 11 and 23. Their benefit in the ablation belongs to the
  winner's configuration, it does not carry over.
- The winner keeps its better BBOB mean, again mostly f6 (-4.69), but on the project's own functions it is much worse on Levy (+4.29),
  Griewank (+2.79) and Styblinski-Tang (+2.31), and better on Schwefel 1.2 (-1.92) and slightly on Ackley and Sphere.

## Directional diversity (new option of gadapt after 0.6.12; 2026-12-28)

The first diversity measure with a clear gain on rotated and non-separable functions: `directional_diversity_probability`. It is not a rate or a width but an
operator: offspring are drawn with the covariance of the kept candidate solutions. Scripts, runs and limits: `analysis/directional_diversity/`. Held-out paired runs,
mean log10 area gap:

| Functions (20 variables, 40,000 evaluations) | Configuration | off | on | Difference (95 % interval) | Runs better / worse |
|---|---|---|---|---|---|
| 10 of gadapt_experiments, shifted and rotated | rotated_functions_20d, 0.8 | -3.41 | -5.12 | -1.71 (-2.02 to -1.42) | 122 / 23 of 150 |
| the same, the control without direction | rotated_functions_20d, 0.8 | -3.41 | -3.58 | -0.17 (-0.50 to +0.14) | 76 / 69 of 150 |
| 17 rotated BBOB functions, instances 300-307 | rotated_functions_20d, 0.8 | -0.07 | -1.94 | -1.87 (-2.10 to -1.64) | 119 / 9 of 136 |
| 10 shifted and rotated | defaults, population 100, 1 | -0.38 | -2.75 | -2.37 (-2.85 to -1.88) | 81 / 19 of 100 |
| 5 non-separable, shifted | rotated_functions_20d, 0.8 | -4.75 | -6.41 | -1.66 (-1.96 to -1.38) | 53 / 22 of 75 |
| 5 separable + 5 non-separable, shifted | defaults, population 100, 1 | -2.74 | -4.75 | -2.01 (-2.40 to -1.62) | 61 / 39 of 100 |
| 10 shifted and rotated, **10 variables**, 20,000 evaluations | defaults, population 100, 1 | -1.75 | -5.82 | -4.07 (-4.51 to -3.65) | 58 / 2 of 60 |
| 10 shifted and rotated, **50 variables**, 50,000 evaluations | rotated_functions_20d, 0.8 | -1.41 | -1.34 | +0.07 (-0.17 to +0.40) | 21 / 17 of 40 |
| 4 of them, 50 variables, 100,000 evaluations | rotated_functions_20d, 0.8 | -2.24 | -1.82 | +0.42 (-0.14 to +0.95) | 9 / 3 of 12 |
| 4 of them, 50 variables, 100,000 evaluations | defaults, population 150, 1 | 2.48 | -0.74 | -3.22 (-4.25 to -2.61) | 12 / 0 of 12 |

- The control without direction shows that the direction information is what helps.
- It hurts separable multimodal functions (Rastrigin, Levy), so it is off by default and is not meant for the separable group.
- Not done: a study with the option in the search space (it needs a release of gadapt first; no search space has it yet), and no `_20d` file was changed.

## GAdapt 0.6.12: the `same_parents` mutation selector (2026-12-29)

No evidence that it helps. Paired test (19,400 runs): choosing same-parent offspring, with the number mutated held equal, changes
the mean log10 area gap by at most 0.04; with `must mutate` and a wide tolerance it hurts. Retune with `same_parents` required
(`full7-0612`): separable -8.998, non-separable -4.944, rotated -2.376 (current winners -9.007, -4.869, -3.660), a tie with the
0.6.11 retune. Ablation of the nine validated trials (1,200 runs): no significant difference in any of them (lowest p 0.10).
The 19,400-run paired test floors solved runs at -8, so it does not see differences in speed among solved runs.
Details: `analysis/same_parents/README.md`.

## GAdapt 0.6.13: directional diversity tuned from the beginning (2026-12-29)

Space `full8-0613` (the option always on), 200 trials per study. 20D validated: non-separable -6.738, rotated -5.724 (current
winners on the same seeds -4.869 and -3.660). Fresh paired seeds: at the same population, switching the option on in the current
files gives -2.45 (non-separable) and -1.90 (rotated). The tuned winners solve the most runs (76 and 61 of 100, against 68 and 54
for the current files with the option on); on the mean score they tie those in the rotated group and are mixed in the
non-separable one. Details: `analysis/directional_diversity_tuned/README.md`.
The 20D winners (trials 121 and 172) are
applied to the `_20d` files of gadapt_experiments (2026-12-29, not committed there when this was written).
50D non-separable (100,000 evaluations) validated: trial 167 -6.609 (trials 170 and 190: -5.860 and -5.925; defaults -0.724).
Unlike 20D (probability 0.94, population 165) it uses the option on 24 % of the mutated candidate solutions, with population 28
and learned coordinates 0.71. Applied to gadapt_experiments as `non_separable_functions_50d.py` (2026-12-30, not committed there
when this was written). Fresh paired seeds: the winner -6.31 (70 of 100 solved),
the same with the option off -6.22 (68), the current file -3.29 (27). So the winner is much better, but not because of
directional diversity, which does not help at 50D non-separable. The gain comes from the learned coordinates (not a diversity
rule): without them -2.96 (28 solved), and without both -2.77, so directional diversity does not help there either.
Every diversity rule of the non-separable winners off, nothing tuned again: 20D collapses (-6.47 -> -0.32, 76 -> 0 solved, almost all
of it the directional diversity); 50D gets a little better (-6.31 -> -6.62, 70 -> 73 solved, better in 85 of 100 pairs).
20D rotated with every rule off: -5.32 -> -3.59 (61 -> 39 solved). Rule by rule (`rules.py`, 20D): only the directional diversity
matters in both winners, and alone it matches them (-6.33/-5.24, 73/62 solved); no other rule changes the mean score measurably
(non-separable: dv columnar secures Ackley, 20 against 9 solved). 50D rotated (second computer, `docs/RESULT_0613_50D_ROTATED.md`): trial 112 validated at -2.783 (option 0.82, population 306,
learned coordinates 0.49). Fresh paired seeds: -2.84 (33 of 100 solved), option off -1.86 (28; better with it in 88 of 100
pairs), without learned coordinates -2.78 (31), without both 0.06 (8). So directional diversity helps here and largely does the
work of learned coordinates; the other rules do not (all off -2.15). Against the current `rotated_functions.py` the gain is not
reliable (-2.29; 53 / 46). As the only diversity rule the option matches the winner (-2.78, 32 solved; without learned coordinates -2.70, 30).
Applied to gadapt_experiments as `rotated_functions_50d.py` (2026-12-30, not committed there when this was written).

## Left to do

1. Cross-comparison: each diversity space's winner against tuned PyGAD random (blend) and both GAdapt controls, on fresh seeds, 25-30
   runs per function, paired Wilcoxon with Holm correction, plus ECDF / convergence plots.
2. Offered, not yet asked for: studies of the crossover diversity rules (co_columnar, co_cost_diversity; about +7 h). The leave-one-out
   ablations of the three `_20d` winners are done (above); the single-rule studies without adaptive_step were stopped by the user.
3. At the end, suggest making 2,000 the default `--evaluations_per_variable` in gadapt_experiments' run files (ask the user).
