---
name: diversity-research
description: The research question of this project - do GAdapt's diversity mutation rules contribute to convergence? - with its study design (one study per rule, two GAdapt controls without diversity, tuned PyGAD random as the cross-library baseline), the diversity search spaces, the ablation scripts, the results so far and the planned fresh-seed cross-comparison with Wilcoxon-Holm tests. Use it whenever the user asks about diversity rules, the controls, adaptive_step, ablations or leave-one-out tests, comparing GAdapt with PyGAD/CMA-ES/SciPy DE for the paper, interpreting diversity results, or planning or running the final comparison, even if they only name a rule (pmr_cost, csr_columnar, parent diversity, ...).
---

# Diversity rules research

The user's research must show that GAdapt's diversity mutation rules contribute to convergence. **Each rule working on its own is
enough**; they need not work together. Results and decisions so far are in `docs/CAMPAIGN_STATE.md` (read it first; keep it current).

## The rules (search flags of `gadapt_hpo/search_space.py`)

| Rule | GAdapt option | What the diversity decides |
|---|---|---|
| pmr_cost | `population_mutation_rate="cost_diversity"` | how many candidate solutions are mutated, by the cost diversity of the population |
| pmr_columnar | `population_mutation_rate="variable_columnar_diversity"` | the same, by the variable columnar diversity |
| parent_selection | `population_mutation_selection="parent_diversity"` | which candidate solutions are mutated: by their parents' diversity |
| csr_columnar | `candidate_solution_mutation_rate="variable_columnar_diversity"` | how many decision variables of a mutated candidate solution are mutated |
| columnar_selection | `candidate_solution_mutation_selection="variable_columnar_diversity"` | which decision variables are mutated |
| dv_columnar / dv_cost | `decision_variable_mutation="variable_columnar_diversity"` / `"cost_diversity"` | how a decision variable is mutated |
| co_columnar / co_cost_diversity | `crossover_probability_method=...` | the crossover probability (not studied yet) |

`adaptive_step` (decision_variable_mutation; a step size learned from the offspring's success, the one-fifth rule) is **not** a
diversity rule. GAdapt uses it on its own, so it cannot be combined with the dv rules. The full6 space counts it as diversity (a quirk
kept for comparability).

## Design (agreed with the user)

- **Diversity spaces** (`DIVERSITY_SPACES`, built from full6 by `_diversity_spaces()`; `DIVERSITY_OFF` and `DIVERSITY_RULES` list
  the flags): `div-none` (control 2: no rule, no adaptive_step), `div-none+as` (control 1: no rule, adaptive_step allowed),
  `div-only-<rule>[+as]` (only that rule, forced on), `div-all` (every mutation rule available, no adaptive_step). `+as` tunes
  adaptive_step as an alternative to the ordinary variable mutation; the dv rules have no `+as` variant. The crossover probability is
  fixed in all of them. Each study: 120 trials (25 random), no warm starts (every space starts alike), all three groups, validation of
  the top 3. Run with `<python> campaign.py diversity [SPACE ...]` (see the hpo-campaign skill).
- **Two baselines:** the GAdapt controls isolate the rules' effect inside one library; tuned **PyGAD with random mutation** (with the
  blend crossover, as decided on 2026-12-20) is the cross-library baseline the user intended, for fairness. PyGAD differs from GAdapt
  in more than diversity, so a win over PyGAD alone does not prove the rules help: say so whenever results are reported.
- The winners of the `+as` spaces all use adaptive_step, so "rule+as vs control 1" measures the rule on top of adaptive_step, and
  "dv rule / div-all vs control 2" the rule without it.
- **Decision of 2026-12-26:** the claim is argued from the tuned `_20d` winners, which combine diversity rules: the influence of each
  rule on the final result (leave-one-out ablation, `analysis/ablation/run_loo.py`) and its usage among the best trials of the studies
  where it was optional. One tuned study per rule is not needed; the single-rule studies without adaptive_step were stopped.

- **Why parent and columnar diversity look neutral**, and how to test better measures of them: the improve-diversity-measures skill
  (traces of the measures during a run, alternative measures as patches, paired comparisons).

## Ablations (paired runs on common seeds)

`analysis/ablation/` holds the scripts used so far: `run_div.py` (leave-one-out of the rules of a trial), `run_div2.py`/`run_div3.py`
(variants), `run.py` (parent-diversity ablation), `analyze_div.py` / `analyze.py` (scores, solved runs, median % of the budget to each
level 1e2..1e-8, phase time ratios with Wilcoxon p), `merge.py`, and their outputs `out*.json`. A script defines `configs` (a dict of
named variants built from a trial's params with flags switched off), runs every config on the same seeds (`run_seed(S, OFFSET, ...)`)
and records the first evaluation at which each level was reached. To ablate another winner, copy `run_div.py`, change the study, the
trial and the variants, then:

```bash
<python> campaign.py python analysis/ablation/run_div.py 14 analysis/ablation/out_<name>.json   # 14 = worker processes
<python> analysis/ablation/analyze_div.py analysis/ablation/out_<name>.json
```

Run them from the repository root (they read `results/<study>.db`). Use 10 runs per function (50 per group) or more; report the
paired Wilcoxon p, not only means.

## The cross-comparison still to do

The claim rests on it, not on the single searches. Plan agreed with the user:

1. Configurations: the validated winner of every diversity space and both controls (GAdapt), the tuned PyGAD random `_20d` (blend), and
   for context PyGAD adaptive, CMA-ES and SciPy DE `_20d`, for each group (separable, non-separable, rotated).
2. Fresh seeds (a new offset, not the tuning or validation seeds), 25-30 runs per function, same budget (20 variables, 2,000
   evaluations per variable), area scoring and also the final gap and the time to 1e-8.
3. Tests: per function and group, paired Wilcoxon of each rule's winner against control 1, control 2 and PyGAD random, with Holm
   correction over the comparisons; report effect sizes (median difference of log10 gaps) and how many functions each rule wins.
4. Plots: ECDF of targets reached over the budget (COCO style) and median convergence curves per group.
5. Write the conclusion honestly: where a rule helps alone (strongest so far: every rule on separable against control 2;
   csr_columnar, parent_selection and div-all on rotated), where it does not (dv rules on non-separable).

Build it as a script in `analysis/` that reads the configurations from the validation files (`candidates[label]["config"]`, labels
from `validation_summary.py --best`) and runs strategies through `gadapt_hpo.strategies.get_strategy(name).run(config, recorder,
bounds, budget, seed)` with `TargetRecorder` (see `run_div.py`), in a process pool, saving raw per-run results to JSON first and
analyzing them separately, so a long run is never repeated for a new statistic.
