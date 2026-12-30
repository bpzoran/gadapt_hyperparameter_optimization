# The tuned 0.6.13 configurations against the current ones (2026-12-29)

Question: what do the `full8-0613` winners (directional diversity always on) add over the current files of gadapt_experiments,
and how much of it comes from the option itself?

`compare.py`, `out/compare_20d.jsonl`: 20 variables, 40,000 evaluations, seeds not used before, paired; non-separable 5 functions x
20 runs (shifted), rotated 10 functions x 10 runs (shifted and rotated). 1,200 runs, 0 errors. Mean log10 area gap, lower is better.

| Arm | Non-separable | Rotated |
|---|---|---|
| Tuned winner (best validated trial) | -6.472 | -5.322 |
| The winner with the option off | -0.402 | -3.409 |
| Current `_20d` file (the one replaced by the winner) | -4.812 | -3.412 |
| Current file with the option at 0.8 (non-separable: population 11 -> 100) | -6.015 | -5.308 |
| Current non-separable file with population 100, option off | -3.567 | (same as current) |
| GAdapt defaults, population 100, probability 1 | -5.338 | -2.719 |
| `rotated_functions_20d` with the option at 0.8 | -6.434 | (same as above) |

A solved run (gap <= 1e-8) is scored 1e-8 x the normalized area under its convergence curve, so solving earlier scores better
(as in validation). An earlier version of this file cut every solved run to -8 and so ignored speed.

Runs solved, of 100:

| Arm | Non-separable | Rotated |
|---|---|---|
| Tuned winner | 76 | 61 |
| Current file with the option on | 68 | 54 |
| Current file | 43 | 39 |
| The winner with the option off | 0 | 35 |

Paired differences (negative: the first one is better; 95 % bootstrap interval; runs better / worse; 100 pairs each):

| Comparison | Non-separable | Rotated |
|---|---|---|
| Option on - off, same population (current file) | -2.45 (-3.03 to -1.87), 61 / 39 | -1.90 (-2.43 to -1.40), 90 / 10 |
| Winner - current file | -1.66 (-2.30 to -1.06), 51 / 49 | -1.91 (-2.57 to -1.27), 78 / 21 |
| Winner - current file with the option on | -0.46 (-0.89 to -0.06), 33 / 67 | -0.01 (-0.47 to +0.50), 55 / 42 |
| Winner - `rotated_functions_20d` with the option on | -0.04 (-0.28 to +0.26), 88 / 12 | |
| Winner - defaults with the option | -1.13 (-1.67 to -0.61), 84 / 16 | -2.60 (-3.33 to -1.89), 68 / 32 |

Wilcoxon with Holm correction over the ten comparisons the script prints:

- Winner against the current file: p = 0.056 (non-separable, not significant) and 1.6e-10 (rotated).
- Winner against the current file with the option on: p = 0.0054 and 0.047. In the non-separable group the two measures point in
  opposite directions: the winner has the better mean (from Griewank: 16 of 20 solved against 8), the current file with the
  option on is better in 67 of 100 runs. In the rotated group the means tie, and the functions differ: the winner is better on
  High Conditioned Elliptic, Schwefel 1.2 and Rosenbrock, the current file with the option on better on Styblinski-Tang, Levy and
  Rastrigin.

## Conclusion (20 variables)

- **Directional diversity helps.** At the same population, switching it on improves both groups clearly. In the non-separable
  group the larger population that the option needs makes the result worse on its own (-3.57 against -4.81), so the gain is not
  the population. Against the replaced file at its own population (11), switching it on is not a reliable gain there
  (-1.20, 56 / 44, p = 0.11).
- **The tuned winners solve the most runs**, but on the mean score they are close to the current files with the option switched on:
  a tie in the rotated group, and in the non-separable group a mixed result (see above).
- The "option off" arm of the winner overstates the effect (that configuration was tuned with the option on). Use the
  "same population" row.
- Caveat for a claim about diversity rules: the option samples from the spread of the kept candidate solutions (closest published
  operator: AREX). `analysis/directional_diversity/` shows that the direction information, not the step size, gives the gain.

## 50 variables, non-separable (2026-12-30)

`compare.py 13 50`, `out/compare_50d.jsonl`: 100,000 evaluations, 5 functions x 20 runs (shifted), seeds not used before, paired,
1,000 runs, 0 errors. The winner is trial 167 (option on 24 % of mutated candidate solutions, population 28, learned coordinates
0.71). "Current file" is `non_separable_functions.py`, which holds the 20-variable configuration since commit `ffbbfe0` of
gadapt_experiments; "earlier 50-variable file" is the one before that commit (tuned for 800 evaluations per variable).

| Arm | Mean score | Runs solved of 100 |
|---|---|---|
| Tuned winner | -6.313 | 70 |
| The winner with the option off | -6.217 | 68 |
| The winner without learned coordinates | -2.963 | 28 |
| The winner without learned coordinates and with the option off | -2.765 | 28 |
| Current file | -3.291 | 27 |
| Current file with the option at 0.8 (population 11 -> 150) | -2.406 | 0 |
| Current file with population 150, option off | -2.354 | 26 |
| Earlier 50-variable file | -3.345 | 31 |
| `rotated_functions.py` with the option at 0.8 | -4.380 | 37 |
| GAdapt defaults, population 150, probability 1 | -2.076 | 10 |

| Comparison (negative: the first one is better) | Difference (95 % interval) | Runs better / worse |
|---|---|---|
| Winner - winner with the option off | -0.10 (-0.52 to +0.29) | 22 / 78 |
| Option on - off at population 150 (current file) | -0.05 (-0.81 to +0.71) | 45 / 55 |
| Winner - current file | -3.02 (-3.85 to -2.18) | 84 / 16 |
| Winner - earlier 50-variable file | -2.97 (-3.87 to -2.07) | 63 / 37 |
| Winner - winner without learned coordinates | -3.35 (-4.18 to -2.51) | 80 / 20 |
| Option on - off, both without learned coordinates | -0.20 (-0.69 to +0.29) | 47 / 53 |

- **Directional diversity does not help here.** Switched off in the winner, the mean score is about the same, and the winner
  without it is better in 78 of 100 runs (Holm p = 7e-05: it solves earlier). The one gain is Griewank (-0.73, 10 runs solved
  against 8). In the current file at population 150 it trades Ackley (+5.45) for Schwefel 1.2 (-5.00).
- **The winner is much better than the older configurations**, mostly on Rosenbrock and Schwefel 1.2 (20 of 20 solved, against
  none).
- **The gain comes from learned coordinates** (covariance adaptation as in CMA-ES; not a diversity rule). Without them the winner
  solves no run of Rosenbrock or Schwefel 1.2 and scores -2.96, not better than the current file.
- **Directional diversity does not replace them either:** with learned coordinates off, switching it on changes the score by
  -0.20 (47 / 53, p = 0.096), so its small effect above is not because the two do the same work.
- The winner's other settings were tuned with learned coordinates on, so the arms without them do not show what a
  configuration tuned without them would reach.
- The other diversity rules of the winner were not tested one by one here.

## Every diversity rule off (2026-12-30)

Arm `winner_no_diversity` of `compare.py`: the non-separable winner with all its diversity rules switched off and nothing tuned again
(the convention of `analysis/ablation/run_loo.py`): no directional diversity; rates and selections random where a diversity rule
was; an adaptive crossover probability fixed at the middle of its range; no diversity target of `adaptive_step`. `adaptive_step` and
the learned coordinates stay (not diversity rules). Same seeds and shifts as above, 100 runs per size, 0 errors.

| | 20 variables | 50 variables |
|---|---|---|
| Tuned winner: mean score / runs solved | -6.47 / 76 | -6.31 / 70 |
| Every diversity rule off | -0.32 / 0 | -6.62 / 73 |
| Only the directional diversity off | -0.40 / 0 | -6.22 / 68 |
| Winner - every rule off (95 % interval) | -6.15 (-6.92 to -5.32) | +0.31 (-0.21 to +0.83) |
| Winner better / worse in | 79 / 21 | 14 / 85 |

- **20 variables: the winner depends on its diversity rules, in practice on the directional diversity.** With it off, the other
  rules add little (-0.40 against -0.32 with all off).
- **50 variables: the diversity rules do not help; the winner is a little better without them** (85 of 100 pairs, p = 5e-10; the
  means differ mostly through Griewank, 13 runs solved against 10). This although its other settings were tuned with the rules on.
- Removing rules without tuning again says what a configuration loses, not what a configuration tuned without them reaches. For 20
  variables there are tuned controls from gadapt 0.6.4 (120 trials each, `gadapt-div-none*-nonseparable-20d-*`): -3.26 (no
  adaptive_step) and -3.18, against -6.74 of the 0.6.13 winner; older library and shorter searches, so only a rough comparison. For
  50 variables there is no tuned control.

## Which diversity rule helps the most, 20 variables (2026-12-30)

`rules.py`, `out/rules_20d.jsonl`: each rule of the two 20D winners removed from the winner ("without"), and as the only
diversity rule ("only"); nothing tuned again, same seeds and shifts as above (100 paired runs each), 2,600 new runs, 0 errors.
Gain above 0 means the rule helps; "without": score without - winner; "only": score with every rule off - only.

| Rule | Non-separable: without | only | Rotated: without | only |
|---|---|---|---|---|
| Directional diversity | **+6.07** (0 solved) | **+6.01** (73) | **+1.91** (35) | **+1.65** (62) |
| dv columnar | +0.01 (67) | +0.05 (0) | -0.16 (62) | -0.30 (36) |
| Parent diversity selection | +0.06 (75) | +0.01 (0) | -0.42 (65) | -0.17 (36) |
| Columnar selection | -0.15 (78) | +0.01 (0) | -0.12 (62) | -0.24 (37) |
| pmr cost | -0.12 (79) | -0.43 (0) | -0.23 (64) | -0.37 (35) |
| pmr columnar | -0.12 (75) | -0.44 (0) | -0.03 (61) | -0.35 (36) |
| csr columnar | not used | | -0.22 (63) | -0.14 (37) |
| Crossover probability by cost diversity | not used | | -0.25 (63) | -0.03 (39) |
| Winner / every rule off | -6.47 (76) / -0.32 (0) | | -5.32 (61) / -3.59 (39) | |

(In brackets: runs solved of 100.)

- **Directional diversity is the rule that matters, in both groups, and it is enough on its own:** with it as the only diversity
  rule the score is -6.33 (73 solved) against the winner's -6.47 (76), and -5.24 (62) against -5.32 (61).
- **No other rule improves the mean score measurably** in either winner, and none does anything as the only rule.
- Two smaller effects in the non-separable winner: without **dv columnar** Ackley is solved in 9 of 20 runs instead of 20 (the
  winner is better in 77 of 100 pairs, p = 2e-05; Griewank goes the other way, so the mean is unchanged), and **pmr cost** makes
  solved runs about 8 % smaller in area (winner better in 75 of 100), again offset on Griewank. Both are looks at single functions
  after the fact.
- The configurations were tuned around the directional diversity (on for 94-95 % of the mutated candidate solutions), so the other
  rules of the decision variables act on few candidates when it is on. This says nothing about what another rule reaches in a
  configuration tuned for it, nor about separable functions. The rotated winner keeps its learned coordinates in every variant.


## 50 variables, rotated (2026-12-30)

`compare.py 13 50`, rotated group of `out/compare_50d.jsonl`: 100,000 evaluations, 10 functions x 10 runs (shifted and rotated),
seeds not used before, paired, 1,200 runs, 0 errors. The winner is trial 112 of the study run on the second computer
(`docs/RESULT_0613_50D_ROTATED.md`; option on 82 % of mutated candidate solutions, population 306, learned coordinates 0.49).
"Current file" is `rotated_functions.py`, which holds the 20-variable configuration; "earlier 50-variable file" is the one before
commit `ffbbfe0` of gadapt_experiments.

| Arm | Mean score | Runs solved of 100 |
|---|---|---|
| Tuned winner | -2.843 | 33 |
| The winner with the option off | -1.861 | 28 |
| The winner without learned coordinates | -2.782 | 31 |
| The winner without learned coordinates and with the option off | 0.064 | 8 |
| The winner with every diversity rule off | -2.148 | 40 |
| Directional diversity as the only diversity rule | -2.782 | 32 |
| The same, without learned coordinates | -2.702 | 30 |
| Current file | -2.286 | 34 |
| Current file with the option at 0.8 | -2.316 | 34 |
| Earlier 50-variable file | -0.968 | 28 |
| GAdapt defaults, population 150, probability 1 | -0.592 | 14 |

| Comparison (negative: the first one is better) | Difference (95 % interval) | Runs better / worse | p (Wilcoxon, uncorrected) |
|---|---|---|---|
| Winner - winner with the option off | -0.98 (-1.33 to -0.69) | 88 / 12 | 8e-16 |
| Option on - off, both without learned coordinates | -2.85 (-3.40 to -2.32) | 99 / 1 | 5e-18 |
| Winner - winner without learned coordinates | -0.06 (-0.35 to +0.23) | 62 / 37 | 0.014 |
| Learned coordinates on - off, both with the option off | -1.93 (-2.46 to -1.41) | 87 / 13 | 4e-15 |
| Every diversity rule off - only the option off | -0.29 (-0.55 to -0.09) | 71 / 29 | 8e-05 |
| Winner - current file | -0.56 (-1.16 to -0.02) | 53 / 46 | 0.53 |
| Current file: option on - off | -0.03 (-0.56 to +0.46) | 56 / 44 | 0.062 |
| Winner - earlier 50-variable file | -1.88 (-2.47 to -1.33) | 72 / 28 | 8e-09 |
| Only directional - winner | +0.06 (-0.08 to +0.29) | 47 / 50 | 0.93 |
| Only directional - every diversity rule off | -0.63 (-0.84 to -0.44) | 63 / 37 | 5e-07 |
| Without learned coordinates: only directional - only the option off (other rules on) | -2.77 (-3.31 to -2.25) | 99 / 1 | 8e-18 |
| Only directional: without learned coordinates - with them | +0.08 (+0.01 to +0.16) | 33 / 66 | 0.004 |

- **Directional diversity helps here**, unlike in the non-separable group at 50 variables. It improves the score on 8 of the 10
  functions (most on Schwefel 1.2, Levy, Rosenbrock, High Conditioned Elliptic and Styblinski-Tang); Sphere and Griewank are
  solved either way.
- **It largely does the work of learned coordinates.** With the option on, taking learned coordinates out changes little
  (-2.84 against -2.78). With learned coordinates on, taking the option out costs 0.98. Without both, the configuration collapses.
- **The other diversity rules do not help:** with the option off, switching the rest off as well makes the score slightly better.
- **Against the current file the gain is not reliable.** The mean is better by 0.56, mostly from Levy (-7.52), while Rosenbrock is
  much worse (+3.72); runs are split 53 / 46 and 33 against 34 are solved.
- **Directional diversity is enough on its own.** As the only diversity rule it matches the winner (-2.78 against -2.84, runs
  47 / 50). Without learned coordinates too, it reaches -2.70 (30 solved). `adaptive_step` stays in all of these.
- **The gain is in the mean score, not in solved runs:** with every diversity rule off, 40 runs are solved (33 for the winner),
  because Ackley ends just under 1e-8 there (10 of 10 runs) and mostly just over it with directional diversity (2 of 10).
- The winner's other settings were tuned with the option on, so the "off" arms do not show what a configuration tuned without it
  reaches.
- The first attempt stalled: the script loaded numpy before `gadapt_hpo` limited the math libraries to one thread, and runs hit
  GAdapt's one-hour timeout. Fixed in `compare.py` and `rules.py`; its rows were dropped. The earlier comparisons had no failed run.
