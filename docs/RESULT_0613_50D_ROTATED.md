# Result: GAdapt 0.6.13 on the rotated functions at 50 variables

Study `gadapt-0613-all-50d-2000-shifted-rotated-area`, run on the second computer on 29-30.12.2026 following `docs/HANDOFF_0613_50D_ROTATED.md`. Not applied to
gadapt_experiments and not compared with the current configurations: both belong to the first computer.

**Result:** the best validated configuration is **top3 (trial 112), -2.783**. The three validated configurations are close:
no pair of them differs significantly (see below).

## Validated scores

Mean log10 area gap over the 10 functions, 10 fresh runs per function (lower is better). No run failed.

| Configuration | Search score | Validated score | Functions better / worse than the baseline | p (Wilcoxon) |
|---|---|---|---|---|
| baseline | not in the search | 0.872 | - | - |
| top1 (trial 166) | -3.168 | -2.645 | 10 / 0 | 0.0020 |
| top2 (trial 172) | -3.139 | -2.691 | 10 / 0 | 0.0020 |
| **top3 (trial 112)** | -3.044 | -2.783 | 10 / 0 | 0.0020 |

- **The baseline is not trial 0.** `validate` scores the default configuration of the strategy (population 64, no directional
  diversity). Trial 0, which the search log calls the baseline (-0.650), is the start configuration of the full8-0613 space
  (population 100, directional diversity probability 1.0). It was not validated, so the gain over the baseline says nothing about the
  gain over the untuned directional diversity configuration.
- **Between the top 3** (paired Wilcoxon over the 10 functions, not corrected for multiple tests): top1 - top3 p = 0.064, top2 - top3
  p = 0.131, top1 - top2 p = 0.770. The validated order is the reverse of the search order.
- The validated scores are 0.26 to 0.52 worse than the search scores (4 runs per function in the search, the best of 200 trials).

## Per function

Mean log10 area gap:

| Function | baseline | top1 (trial 166) | top2 (trial 172) | top3 (trial 112) |
|---|---|---|---|---|
| sphere | -5.513 | -8.497 | -8.497 | -8.515 |
| rastrigin | 1.952 | 1.312 | 1.519 | 1.306 |
| styblinski_tang | 1.795 | 0.487 | 1.738 | 1.441 |
| high_conditioned_elliptic | 7.044 | 5.511 | 5.543 | 5.304 |
| levy | 1.168 | -7.692 | -8.441 | -8.436 |
| rosenbrock | -1.513 | -4.024 | -4.959 | -4.125 |
| ackley | 0.434 | -7.819 | -7.828 | -8.021 |
| griewank | -2.091 | -8.385 | -8.406 | -8.411 |
| schwefel_1_2 | 4.158 | 1.412 | 1.162 | 0.388 |
| expanded_schaffer_f6 | 1.289 | 1.245 | 1.260 | 1.239 |

Gaps f - f* of top3 (trial 112) (below 1e-8 the area scoring applies: the run was solved, and a smaller value means faster):

| Function | Mean gap | Median gap |
|---|---|---|
| sphere | 3.05e-09 | 3.04e-09 |
| rastrigin | 21 | 20.9 |
| styblinski_tang | 38.2 | 21.2 |
| high_conditioned_elliptic | 2.51e+05 | 1.91e+05 |
| levy | 3.67e-09 | 3.63e-09 |
| rosenbrock | 0.000105 | 5.53e-05 |
| ackley | 1.08e-08 | 1.14e-08 |
| griewank | 3.88e-09 | 3.89e-09 |
| schwefel_1_2 | 2.96 | 2.56 |
| expanded_schaffer_f6 | 17.3 | 17.4 |

## Configuration of the best one (top3 (trial 112))

The other configurations are in the validation file.

```json
{
 "directional_diversity_probability": 0.8221926032688597,
 "learned_coordinates": true,
 "learned_coordinates_probability": 0.4859964901356046,
 "population_size": 306,
 "keep_elitism_percentage": 60.85224371180853,
 "crossover_parents_ratio": 0.38591372173703564,
 "immigration_number": 0,
 "parent_selection": "random",
 "percentage_of_mutation_candidate_solutions": 54.06441856898128,
 "pmr_cost_diversity": false,
 "pmr_columnar": true,
 "pmr_random": true,
 "pmr_strict": true,
 "pmr_lookback": false,
 "population_mutation_selection": "same_parents, random",
 "must_mutate_for_same_parents": false,
 "same_parents_tolerance": 0.0003683126377080453,
 "csr_columnar": true,
 "csr_random": true,
 "csr_strict": false,
 "csr_adaptive_step": false,
 "candidate_solution_mutation_selection": "random",
 "percentage_of_mutation_decision_variables": 9.33029519329506,
 "dv_adaptive_step": true,
 "adaptive_step_random_probability": 0.09363310597279641,
 "as_diversity_target": true,
 "adaptive_step_min_success_rate": 0.029403854888642694,
 "csm_adaptive_step": true,
 "normal_distribution_mutation_max_std_dev": 0.37226122921098465,
 "mutation_focus_generations": 1.0,
 "mutation_focus_exploration_probability": 0.08675908636068175,
 "crossover_type": "uniform",
 "co_columnar": false,
 "co_cost_diversity": true,
 "co_fixed": false,
 "crossover_min_probability": 0.8840317236359462,
 "crossover_max_probability": 0.5892513684194418,
 "saturation_reset_enabled": true,
 "saturation_to_reset": 6,
 "parent_pool": "survivors"
}
```

## The run

| | |
|---|---|
| Completed trials | 200 of 200 (60 random start trials); 4 more were interrupted (FAIL) |
| Computer | Windows 11 Education (10.0.26300), Intel Core Ultra 7 255H, 16 logical CPUs, 16 workers, 32 GB |
| Software | Python 3.12.10, gadapt 0.6.13 (vendored), numpy 1.26.4, optuna 5.1.0 |
| Computing time | about 15 hours: 14.4 h for the completed trials (277 s per feasible trial on average), 36 min for the validation |
| Elapsed | 29.12 10:07 to 30.12 13:46, with the stalls and a pause overnight (29.12 23:47 to 30.12 07:45) |

## What went wrong

- **Three stalls.** Windows put the laptop into Modern Standby (first at 29.12 10:40) once its display was off, although it was on AC
  power and `campaign.py` asked it to stay awake (ES_SYSTEM_REQUIRED). Trials 10, 12 and 14 each made no progress for 60 minutes, and
  the runner gave up after its third attempt at 13:39. About 3 hours were lost. From 15:03 on it ran under a small wrapper outside the
  repository that also asks for the display to stay on (ES_DISPLAY_REQUIRED): no further stall. `campaign.py` could do the same on Windows.
- **Repeated random trials.** Every restart seeds the sampler again, so during the random start trials it draws the same configurations
  again. Trials 11, 13 and 15 repeat trial 4, and trials 16-20 repeat trials 5-9 (with other run seeds): 8 of the 200 completed trials
  are repeats. Trial 21 repeats the interrupted trial 10.
- **Overwritten log lines.** On Windows a restarted study wrote over the STALLED/FAILED lines of the runner in the log. The database is
  not affected (integrity check: ok).
- **Trial 150** was interrupted by the pause, at the user's request.
- **13 trials with the score 6.0** (4, 11, 13, 15, 26, 37, 40, 43, 46, 47, 52, 60, 62) are configurations rejected before running (for
  example no operator chosen for a mutation step). No run failed in any other trial.
- **Varying speed.** Similar configurations took from about 160 s to more than 400 s at different times of the day; the cause was not
  found. The scores do not depend on it: the budget is a number of evaluations.
