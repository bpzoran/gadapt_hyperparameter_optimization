# gadapt_hyperparameter_optimization

> **Continuing the 20-variable campaign (any computer, macOS or Windows):** the current tuning campaign (GAdapt, PyGAD, CMA-ES and
> SciPy DE at 20 variables and 2,000 evaluations per variable, and the study of GAdapt's diversity rules) is run with the
> cross-platform `campaign.py` (see its docstring). Where it stands, the decisions and the results are in
> [docs/CAMPAIGN_STATE.md](docs/CAMPAIGN_STATE.md). Claude Code skills in `.claude/skills/` describe the workflows: `hpo-campaign`
> (set up, run, resume, monitor), `apply-tuned-config` (write the winners into gadapt_experiments) and `diversity-research`. Since
> this README was first written the project also tunes SciPy DE, CMA-ES and PyGAD (`--strategy`), and the studies run with the
> vendored gadapt 0.6.4 (`vendor/`).

Hyperparameter optimization of [GAdapt](https://pypi.org/project/gadapt/) **with diversity mutation**, on all the benchmark functions of
the `gadapt_experiments` project **together**: one study, one score per configuration, computed over every function and number of
variables. Nothing else is optimized or run: there is no SciPy DE, CMA-ES or PyGAD in this project.

GAdapt is installed from PyPI without a pin, so a fresh install always gets the newest release (0.5.6 at the time of writing). The
installed version is saved with every study, and resuming a study with another version prints a warning.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

## Use

```bash
python -m gadapt_hpo space                          # the 10 optimized parameters and their ranges
python -m gadapt_hpo problems                       # the benchmark problems, their budgets and optima
python -m gadapt_hpo optimize --trials 200          # start (or resume) the study
python -m gadapt_hpo report                         # the best configurations
python -m gadapt_hpo validate --top 3               # re-score the baseline and the best ones on fresh seeds
pytest                                              # fast tests (no optimization is run)
```

The defaults are the requested ones: `--budget-mode evaluations_per_variable --evaluations-per-variable 800`, scalable functions with
10, 30 and 50 variables (`--dimensions`, at most 50). `--workers` (default: one per CPU) is the number of processes that run GAdapt in
parallel inside a trial. A study is stored in `results/<study-name>.db` (SQLite): stop it with Ctrl-C and run the same command to
resume it. A study can only be resumed with the settings it was started with.

### Example: the multi-dimensional functions at 50 variables

One study for the six scalable functions (Sphere, Rosenbrock, Rastrigin, Ackley, Griewank, Styblinski-Tang), all at 50 variables with
800 evaluations per variable (a budget of 40,000 per run). The 2-variable functions and the trigonometric functions, which have a fixed
number of variables, are left out.

```bash
python -m gadapt_hpo optimize --study-name all-functions-50d \
    --functions sphere rosenbrock rastrigin ackley griewank styblinski_tang --dimensions 50 \
    --runs-per-problem 4 --instances 4 --trials 250 --startup-trials 40
python -m gadapt_hpo validate --study-name all-functions-50d --top 3 --validation-runs 20
```

## What is optimized

GAdapt with diversity mutation, configured as in `gadapt_experiments` (`research_experiments/runners/experiment.py`). The ten tuned
parameters (`gadapt_hpo/search_space.py`; `python -m gadapt_hpo space` prints the ranges):

`population_size`, `keep_elitism_percentage`, `percentage_of_mutation_candidate_solutions`,
`percentage_of_mutation_decision_variables`, `population_mutation`, `candidate_solution_mutation`, `decision_variable_mutation`,
`crossover_probability`, `immigration_number`, `crossover`.

Not tuned, fixed as in the experiments: `parent_selection="roulette_wheel"`, `ensure_unique_individuals=False`,
`mutation_focus_generations=None`, the normal-distribution step limits (GAdapt defaults). The first trial of every study is the current
configuration of the experiments project (`BASELINE`), so a study always contains the reference it has to beat.

## Benchmark functions

Copied unchanged from `gadapt_experiments/research_experiments/functions/` into `gadapt_hpo/benchmarks/functions/`, with the bounds of
their use cases:

| function | variables | bounds |
|---|---|---|
| Sphere, Rastrigin | 10, 30, 50 (any up to 50) | [-5.12, 5.12] |
| Rosenbrock | same | [0.5, 1.5] |
| Ackley | same | [-4, 4] |
| Griewank | same | [-50, 50] |
| Styblinski-Tang | same | [-5, 5] |
| Beale / Himmelblau / Booth | 2 | [-4.5, 4.5] / [-6, 6] / [-10, 10] |
| Separated trig arithmetic / Highly coupled trigonometric / Moderately coupled trigonometric | 5 / 7 / 8 | per variable, as in their use cases |

With the default dimensions that makes 24 problems per configuration. The trigonometric functions have no known optimum, so their
`f*` is the best value of many SciPy differential-evolution runs (`gadapt_hpo/benchmarks/reference_optima.json`, recomputed with
`python -m gadapt_hpo reference`); for them the gap is a gap to the best known value.

### Shifted functions (default)

`--function-transform shifted` (default), `none`, `rotated` or `shifted_rotated` transform the six scalable functions as in
`gadapt_experiments`: `f_T(x) = f(R (x - o) + x_base*)`. This matters for the result: the optimum of Sphere, Rastrigin, Ackley and
Griewank (and of Rosenbrock here) is the centre of the search box, which GAdapt's blending crossover favours, so a configuration tuned
on the original functions would be tuned for that bias. The shifts are random, deterministic and different for the runs of a problem
(`--instances`, default 3). They are generated with their own seed salt, so they are **not** the instances published in
`gadapt_experiments/research_experiments/functions/transforms/`, which stay unseen by the optimization.

## The score

For every GAdapt run the gap to the optimum is `g = max(f_best - f*, 1e-8)`. A failed run (GAdapt reports no success, the configuration
or the function raises an error) counts as a gap of `1e6`. The score of a problem is the mean of `log10(g)` over its runs, and the
**score of a configuration is the mean over all problems** (lower is better, in orders of magnitude of the gap):

- every function and every number of variables weighs the same, whatever the scale of its values (Griewank has bounds of ±50, Booth
  reaches 0 exactly);
- a configuration is never tuned for one function: there is no per-function study;
- gaps below `1e-8` are solved and are not told apart.

A GAdapt run has exactly the budget `800 x variables` evaluations (`exit_check="evaluations"`); the run is checked, and the
optimization stops with an error if GAdapt ever makes more evaluations than the budget.

Every trial scores its configuration on new seeds (`--seeds per_trial`, the default), so the sampler cannot memorize a lucky seed.
The trial scores are still optimistic, because the best configurations were selected for them: always run `validate`, which re-scores
the baseline and the best configurations on seeds the study never used, with more runs per problem, and compares them problem by
problem (number of problems better/worse, Wilcoxon signed-rank test over the problems).

## Notes

- Sampler: Optuna TPE (multivariate). A trial takes `24 problems x runs-per-problem` GAdapt runs; the runs are independent and are
  distributed over the worker processes (forked; one BLAS thread per process).
- Population size is tuned here. In the `gadapt_experiments` comparison all strategies share one population size setting, so if the
  optimized value differs from 64, the GAdapt population is no longer equal to that of the other strategies.
- Project layout: `gadapt_hpo/benchmarks/` (functions, bounds, transforms, reference optima), `search_space.py`, `evaluation.py` (runs
  and score), `optimizer.py` (Optuna study), `reporting.py` (report and validation), `cli.py`.
