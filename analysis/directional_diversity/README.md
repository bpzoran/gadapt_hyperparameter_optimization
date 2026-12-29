# Directional diversity (gadapt after 0.6.12, option `directional_diversity_probability`; 2026-12-28)

Question: is there a diversity measure that improves the convergence on non-separable and rotated functions? Every measure before was a number (a rate, a
width, a selection weight), and none beat a constant matched to its own average (`analysis/diversity_usage`, `analysis/rate_rules`). This one keeps the
spread of the kept candidate solutions as vectors, so it knows that variables change together, and creates the offspring from it.

The idea is not new: see the docstring of `DirectionalDiversity` in gadapt (closest: AREX, Akimoto et al. 2009).

```
python analysis/directional_diversity/bench.py run rot 14     # rot, non, dflt, bbob, d50, d50full, d10; 3-7 minutes each with 14 workers
python analysis/directional_diversity/bench.py show rot
```

A rerun skips the finished runs. The section d10 writes ten 10-variable transform files into gadapt_experiments (they are generated from a fixed seed; delete them afterwards). `out/*.jsonl` has one line per run. "off" and "on" are the option at 0 and at the given probability, with the same seeds.
Mean log10 area gap, lower is better:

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

The bbob row needs `coco-experiment`. `_nodir` (the control without direction) gives every variable the same spread, drawn independently: nearly all of the gain is lost, so it
comes from the directions, not from the step sizes or the centre.

Against the configuration that was tuned for the non-separable group (non_separable_functions_20d, population 11): rotated_functions_20d with 0.8 is at -6.41 against -4.98,
-1.42 (-1.72 to -1.07). It wins on Rosenbrock (-4.3) and Griewank (-5.6), and loses on Ackley (+0.7) and Schwefel 1.2 (+1.1), which both solve, and on expanded Schaffer F6 (+0.95).

Limits:

- Separable multimodal functions get much worse with probability 1 (defaults: Rastrigin +4.8, Levy +6.0 orders), so it must stay off there.
- With 50 variables it helps the default options, but not rotated_functions_20d (Rosenbrock gets worse, 3 runs only).
- The constants were chosen on other seeds of the same ten functions; the BBOB functions were not used for any choice. No configuration has been tuned with the option.
