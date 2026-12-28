# Controlled test of the population mutation rate rules (gadapt 0.6.11; 2026-12-28)

Results and conclusions: `docs/CAMPAIGN_STATE.md`, section "Controlled test of the rate rules: population size and stagnating functions".

Question: does it help to set how many offspring are mutated from the diversity (or the progress) of the population, when only that changes?
Everything else is fixed per base, including the population size, so all arms have the same offspring count and generations.

- `run.py` runs every arm on every base and group with the same seeds (offset 8000, 10 runs per function), and logs the mutated share of the
  offspring per quarter of the budget. Output: `out/runs.jsonl`, one line per run. A rerun skips the finished runs (pause = stop it, resume = the
  same command). Takes about 80 minutes with 14 workers.

  ```
  PYTHONPATH=vendor/gadapt-0.6.11:. .venv/bin/python analysis/rate_rules/run.py 14
  ```

- `analyze.py` prints, per group and base, the score and share of every arm. For each rule it compares against the constant shares
  interpolated at the rule's own share in the same run ("vs matched", the effect of the timing), and against the best constant. It ends with
  the pooled matched comparison and the regret against the best constant.

  ```
  .venv/bin/python analysis/rate_rules/analyze.py
  ```

Bases:

| Base | Configuration | Population | Offspring per generation |
|---|---|---|---|
| B32 | full7-0611 baseline | 32 | 16 |
| B128 | the same with population 128 | 128 | 64 |
| T254 | warm-start trial 5 of the rotated 0611 study (keep 76 %, 3 immigrants) | 254 | 60 |

In all three, the mutation selection is random and the limit is the number of offspring.

Groups:

- separable, non-separable and rotated: the functions and shifts of the gadapt-0611 studies;
- stagnating: BBOB f7, f20, f21, f22 and f24, instances 101-110.

The `stag` arm is not a GAdapt option. It patches the strict rule to mutate s / (s + 10) of the offspring, where s is the number of
generations without improvement.

The fork pool needs `gc.collect(); gc.freeze()` before it starts, or it can hang on the inherited Optuna SQLite connection.
