# The `same_parents` mutation selector (GAdapt 0.6.12)

Question: does choosing offspring of "the same parents" for population mutation help?
"The same" means parent structural diversity <= `same_parents_tolerance`.

## Paired test (`run.py`, `analyze.py`, `out/runs.jsonl`)

19,400 runs, 0 errors. 20D, 40,000 evaluations, 10 paired runs per function.
Score = mean log10 area gap, lower is better, floor -8.

Two comparisons for every `same_parents` arm:

- **matched**: against random selection with the same mutated share (interpolated
  between the random arms). This asks *which* offspring to mutate.
- **plain**: against random selection with the same requested share. This also
  includes the change in *how many* are mutated.

Pooled over separable, non-separable and rotated, populations 32, 128 and 254
(mean paired difference, below 0 = `same_parents` better):

| tolerance | must mutate all same | vs matched | p | vs plain | p |
|---|---|---|---|---|---|
| 0     | yes | -0.010 | 0.19   | -0.022 | 5e-4  |
| 0     | no  | -0.007 | 0.15   | -0.007 | 0.15  |
| 5e-9  | yes | -0.032 | 0.004  | -0.069 | 1e-9  |
| 5e-9  | no  | -0.008 | 0.17   | -0.008 | 0.17  |
| 0.001 | yes | +0.083 | 7e-7   | +0.335 | 5e-26 |
| 0.001 | no  | -0.025 | 0.011  | -0.025 | 0.011 |
| 0.03  | yes | +0.088 | 3e-9   | +0.554 | 2e-39 |
| 0.03  | no  | -0.038 | 0.48   | -0.038 | 0.48  |

Reading it:

- With the number mutated held equal (`must mutate` off), the effect of *which*
  offspring is at most 0.04 orders of magnitude. That is below the run-to-run noise.
- With `must mutate` on and a wide tolerance, nearly every offspring counts as
  "same parents", so nearly all are mutated. That hurts, by up to 0.55 orders.
- The one clearer gain is separable functions with population 32, at the default
  tolerance with `must mutate` on (-0.32 to -0.38 against matched). The share there
  rises during the run, so the matched comparison does not fully remove the effect
  of *when* the amount grows.
- On large populations with tolerance 0 the same-parent share is 0: continuous
  parents are practically never identical, and the selector is then random.

On the current winners (against random selection, pooled): no arm is significantly
better; tolerance 0.001 with `must mutate` is worse (+0.42, p=0.011).

- Separable winner: already at the floor (-8), nothing to gain.
- Non-separable winner: mutates 100 % of offspring, so the choice cannot matter.
- Rotated winner: arms that are random in all but name still differ by up to 0.25,
  which is the noise level of a 10-run comparison on one group.

## Retune

`campaign.py tune gadapt_0612`: space `full7-0612`, `same_parents` required in every trial. Validation on the seeds of the
0.6.11 retune (mean log10 area gap, lower is better; best of the three validated trials):

| Group (20D) | 0.6.11 retune | 0.6.12 retune with `same_parents` | Current winner |
|---|---|---|---|
| Separable | -9.007 | -8.998 | -9.007 |
| Non-separable | -4.673 | -4.944 | -4.869 |
| Rotated | -2.445 | -2.376 | -3.660 |

The retune ties the like-for-like 0.6.11 retune and does not beat the current winners. The rotated winner uses learned
coordinates, which neither retune space has, so that column is not a like-for-like comparison.

## Ablation (`ablate.py`, `out/ablation.jsonl`)

The three validated trials of each group, with `same_parents` and with it removed from `population_mutation_selection`
(nothing left: `random`). 1,200 runs, 0 errors, 10 paired runs per function, seeds not used before. Difference =
with - without, below 0 means `same_parents` helps.

| Group | Trial | With | Without | Difference | Runs better / worse | p |
|---|---|---|---|---|---|---|
| Separable | 1 | -8.000 | -7.840 | -0.160 | 1 / 0 of 50 | 0.32 |
| Separable | 2 | -8.000 | -7.840 | -0.160 | 1 / 0 of 50 | 0.32 |
| Separable | 3 | -8.000 | -8.000 | 0.000 | 0 / 0 of 50 | - |
| Non-separable | 1 | -4.224 | -4.366 | +0.142 | 15 / 15 of 50 | 0.75 |
| Non-separable | 2 | -4.405 | -4.655 | +0.251 | 13 / 17 of 50 | 0.22 |
| Non-separable | 3 | -4.668 | -4.476 | -0.192 | 17 / 13 of 50 | 0.30 |
| Rotated | 1 | -2.205 | -2.255 | +0.049 | 36 / 34 of 100 | 0.97 |
| Rotated | 2 | -2.119 | -2.168 | +0.048 | 31 / 38 of 100 | 0.80 |
| Rotated | 3 | -1.821 | -1.954 | +0.133 | 35 / 35 of 100 | 0.68 |

No configuration is measurably better or worse with `same_parents`. The two separable differences come from a single run.

## Conclusion

**There is no evidence that `same_parents` helps convergence.**

- Which offspring are mutated (the number held equal) changes the result by at most 0.04 orders of magnitude in the paired test.
- The retuned configurations perform the same when `same_parents` is replaced by random selection.
- With `must mutate` on and a wide tolerance it hurts, because nearly every offspring is then mutated.
- One possible gain: separable functions, population 32, default tolerance, `must mutate` on (-0.32 to -0.38). The amount
  mutated also changes over the run there, so it is not clearly an effect of the choice.

It should not be used as support for the claim that diversity rules contribute to convergence.
