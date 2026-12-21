# State of the 20-variable, 2,000-evaluations-per-variable tuning campaign

Last updated 2026-12-20. This file is the hand-off between computers: what was decided, what has run, what the results are and what is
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

## Left to do

1. Cross-comparison: each diversity space's winner against tuned PyGAD random (blend) and both GAdapt controls, on fresh seeds, 25-30
   runs per function, paired Wilcoxon with Holm correction, plus ECDF / convergence plots.
2. Offered, not yet asked for: leave-one-out ablations of the non-separable and rotated winners; studies of the crossover diversity
   rules (co_columnar, co_cost_diversity; about +7 h); the five single-rule spaces without adaptive_step.
3. At the end, suggest making 2,000 the default `--evaluations_per_variable` in gadapt_experiments' run files (ask the user).
