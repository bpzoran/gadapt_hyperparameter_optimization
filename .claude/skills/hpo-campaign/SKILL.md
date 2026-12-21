---
name: hpo-campaign
description: Run, resume, pause, queue and monitor the hyperparameter tuning campaign of this repository (GAdapt, PyGAD random/adaptive, CMA-ES and SciPy DE tuned with Optuna at 20 variables and 2,000 evaluations per variable, area scoring, plus the GAdapt diversity studies), on macOS or Windows. Use it whenever the user asks to start or continue tuning, check the progress of a study or search, pause or resume it, set the project up on a new computer, queue the next algorithm, or read validation results, even if they only say "check the progress", "resume", "continue on this computer" or "what's running".
---

# Running the tuning campaign

The campaign tunes the five algorithms of the sibling project `gadapt_experiments` and studies GAdapt's diversity rules. Where it
stands (what has run, the results, the user's decisions, what is left) is in `docs/CAMPAIGN_STATE.md`: read it first, and update it
whenever a step finishes, because it is how the work moves between computers.

## Setting up a computer

Python 3.12 (see `.python-version`). The studies use the **vendored gadapt 0.6.4** (`vendor/gadapt-0.6.4`), not the PyPI release:
`campaign.py` puts it first on the path, so always run tuning through `campaign.py` rather than `python -m gadapt_hpo` directly. The
strategy `gadapt_067` (the full7 space) runs with `vendor/gadapt-0.6.7` instead (`VENDORS` in campaign.py); `campaign.py python` and
`campaign.py hpo` always use 0.6.4, so run a check that needs 0.6.7 with `PYTHONPATH=vendor/gadapt-0.6.7:.`. To vendor a new release:
the PyPI sdist (check its sha256 against PyPI), its `gadapt/` folder with LF line endings plus `PKG-INFO` as
`gadapt-X.Y.Z.dist-info/METADATA`.

macOS / Linux:
```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements-lock.txt
.venv/bin/pip install -e ".[dev]"
.venv/bin/python campaign.py hpo --help
```

Windows (PowerShell):
```powershell
py -3.12 -m venv .venv
.venv\Scripts\pip install -r requirements-lock.txt
.venv\Scripts\pip install -e ".[dev]"
.venv\Scripts\python campaign.py hpo --help
```

Below, `<python>` means `.venv/bin/python` (macOS/Linux) or `.venv\Scripts\python` (Windows). Check the setup with the tests,
which run in a few seconds: `<python> campaign.py python -m pytest -q`.

The validation files (`results/*_validation.json`, all studies) and the study databases of the 20d-2000 campaign
(`results/*20d-2000*.db`) are committed, so a new computer can resume, analyze or re-validate them; a study that was still running
when its database was committed is resumed from that snapshot (later trials of the other computer are lost unless its database is
committed again). Older databases (50 variables, 10,000 per variable) stay local.

## Running

`campaign.py` is the cross-platform runner. It does what `run_20d_2000_campaign.sh` / `run_20d_2000_diversity.sh` do (same study
names, logs, `.done` files), so either can resume the other's work; on Windows only `campaign.py` works.

```bash
<python> campaign.py tune gadapt                       # one algorithm, three groups: study + validation of the top 3
<python> campaign.py tune gadapt_067                   # GAdapt 0.6.7, full7 space, 100 trials (20), warm start "gadapt_067"
<python> campaign.py tune pygad_random pygad_adaptive --blend   # several in a row; --blend = PyGAD with the blend crossover
<python> campaign.py tune gadapt_noas cmaes scipy_de --dimensions 2 --groups separable   # the 2-variable campaign, one group
<python> campaign.py tune pygad_random pygad_adaptive --blend --dimensions 2 --groups separable   # (campaign_2d_2000.json)
<python> campaign.py diversity                         # all diversity spaces; or name them: diversity div-none div-all
<python> campaign.py tune cmaes --after results_20d_2000_pygad_adaptive_blend_area.done   # queue behind another runner
<python> campaign.py tune scipy_de --dry-run           # print the commands only
```

It keeps the computer awake (caffeinate on macOS, SetThreadExecutionState on Windows) unless `--no-keep-awake`. Each step logs to
`results_20d_2000_<study>.log` (and `..._validate.log`); the runner prints one line per finished step. Runs take hours (see the
durations in the state file), so start them in the background (a background shell task, or a terminal the user leaves open) and do
not poll in a loop: check when the user asks or when the task finishes.

**Pause:** stop the runner (Ctrl-C, or stop the background task); it stops the running gadapt_hpo process and its workers too. On macOS,
if a runner started by the bash scripts is stopped, check that no `gadapt_hpo` process is left (`pgrep -fl gadapt_hpo`) and stop
leftovers by their pid. **Resume:** run the same command again. Finished steps (validation file present) are skipped; a study
continues with its remaining trials (trials interrupted while RUNNING are marked FAIL first). A step whose log is quiet for 60
minutes is killed and restarted, at most 3 times.

## Checking progress

```bash
<python> .claude/skills/hpo-campaign/scripts/progress.py               # 20d-2000 studies: trials done, running, best, validated
<python> .claude/skills/hpo-campaign/scripts/progress.py blend div-    # only names containing these
<python> .claude/skills/hpo-campaign/scripts/validation_summary.py "results/cmaes-*-20d-2000-*-area_validation.json" --best
<python> .claude/skills/hpo-campaign/scripts/validation_summary.py results/<study>_validation.json [--configs]
```

When reporting progress, give the trial count against the target (GAdapt 250, PyGAD 200, DE 150, CMA-ES 100, diversity 120), the best
score so far, which groups are validated, and an estimate of the finish time from the recent seconds per trial. Search scores (best
trial) are optimistic; only validated scores count for decisions.

## How a study is set up (and why)

- **Budget:** `--evaluations-per-variable 2000 --dimensions 20 --instances 4`. Groups: separable (5 functions, shifted, 8 runs per
  function and trial), non-separable (5, shifted, 8 runs), rotated (all 10, shifted_rotated, 4 runs, to keep the cost similar).
- **Area scoring** (`--scoring area`): a solved run (gap 1e-8) scores 1e-8 x A, A the normalized area under its clipped log10
  convergence curve, so faster solves rank better; unsolved runs keep their final gap (the user decided speed must not count for
  them). Lower is better.
- **Warm starts** (`--enqueue`) come from `campaign_20d_2000.json` (`warm_starts`, or `warm_starts_blend` for `--blend`): the validated
  top 3 of the 10,000-per-variable studies. **Extras** (`--extra`) are validated next to the top 3: the current `_20d` file of
  gadapt_experiments and the 50-variable configuration, so the comparison with what is in use comes for free.
- **Validation:** `validate --top 3 --validation-runs 10` re-scores the baseline, the top 3 and the extras on fresh seeds. Its JSON
  (`results/<study>_validation.json`) has `candidates[label] = {score, problems_better, problems_worse, wilcoxon_p, problems{fn:
  {mean_log_gap, mean_gap, median_gap}}, config}`.
- **Search spaces:** GAdapt `full6` (at least one diversity rule; inactive parameters not suggested); PyGAD `native` or `standard`
  (`--blend`); CMA-ES and DE `standard`; diversity spaces in `gadapt_hpo/search_space.py` (`DIVERSITY_SPACES`).

To add a new kind of study, extend `campaign.py` (and keep the bash scripts' naming), add its warm starts/extras to
`campaign_20d_2000.json`, and add a test in `tests/test_project.py`.

## After an algorithm finishes

Apply its winners to gadapt_experiments with the `apply-tuned-config` skill, commit (and push if possible), update
`docs/CAMPAIGN_STATE.md`, commit the new `results/*20d-2000*` files of this repository, then start the next algorithm. The order the
user asked for was GAdapt, PyGAD random, PyGAD adaptive, CMA-ES, SciPy DE; CMA-ES and SciPy DE were run early while a PyGAD decision
was pending. If a result looks wrong (a tuned configuration far worse than the current one, as with native-only PyGAD), stop and ask
the user before applying it.
