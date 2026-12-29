# Handoff: tune GAdapt 0.6.13 on the rotated functions at 50 variables

Instructions for Claude Code on a second computer (written 2026-12-29).

## Your task

Run **one** study and its validation:

| | |
|---|---|
| Study | `gadapt-0613-all-50d-2000-shifted-rotated-area` |
| Functions | the 10 of gadapt_experiments, shifted and rotated, 50 variables |
| Budget | 2,000 evaluations per variable = 100,000 per run |
| Trials | 200 (60 random start trials), 4 runs per function and trial |
| Search space | `full8-0613`: `directional_diversity_probability` is always on (0.1 to 1); every other rule is optional |
| GAdapt | the vendored `vendor/gadapt-0.6.13` (`campaign.py` selects it) |

The first computer is running the other three studies (20D non-separable, 20D rotated, 50D non-separable).
**Do not run them here.** Always pass `--groups rotated`: without it `campaign.py` also starts 50D non-separable.

## Rules that keep the repository free of conflicts

Both computers work in the same repository, and the first one has tracked files that change while it tunes.

- Create or change **only** these three files:
  - `results/gadapt-0613-all-50d-2000-shifted-rotated-area.db`
  - `results/gadapt-0613-all-50d-2000-shifted-rotated-area_validation.json`
  - `docs/RESULT_0613_50D_ROTATED.md` (your report, a new file)
- Do **not** edit `docs/CAMPAIGN_STATE.md`, `campaign.py`, `campaign_*.json`, `gadapt_hpo/`, `tests/`, `vendor/`, the skills,
  or any other file under `results/`.
- Do **not** apply the result to gadapt_experiments. This overrides "After an algorithm finishes" in the `hpo-campaign` skill.
- Never use `git add -A`, `git add .` or `git commit -a`. Name the three files.
- While the study is running, do not `git pull`, `rebase`, `stash`, `checkout` or `reset`: they can replace a database
  that is being written.
- Commit and push only after the user says so. Never force-push. If a pull or rebase reports a conflict, stop and ask.

## 1. Get the repository

A new computer:

```bash
git clone https://github.com/bpzoran/gadapt_hyperparameter_optimization.git
```

An existing clone: `git status` must be clean (if it is not, ask the user what to do with the changes), then

```bash
git pull --ff-only
```

Check that the needed files are there. If one is missing, the first computer has not pushed yet: stop and tell the user.

```bash
git ls-files vendor/gadapt-0.6.13/gadapt-0.6.13.dist-info/METADATA campaign_50d_2000.json docs/HANDOFF_0613_50D_ROTATED.md
```

## 2. Set up Python 3.12

The line `gadapt @ file://...` of `requirements-lock.txt` points to a file that exists only on the first computer, so leave it
out. Neither GAdapt nor this project has to be installed: `campaign.py` puts the vendored GAdapt and the repository on the path.

macOS / Linux:

```bash
python3.12 -m venv .venv
grep -v '^gadapt @' requirements-lock.txt > .venv/requirements.txt
.venv/bin/pip install -r .venv/requirements.txt
```

Windows (PowerShell):

```powershell
py -3.12 -m venv .venv
Get-Content requirements-lock.txt | Where-Object { $_ -notmatch '^gadapt @' } | Set-Content .venv\requirements.txt
.venv\Scripts\pip install -r .venv\requirements.txt
```

Below, `<python>` is `.venv/bin/python` or `.venv\Scripts\python`.

## 3. Check before starting

```bash
<python> campaign.py python -m pytest -q
<python> campaign.py tune gadapt_0613 --dimensions 50 --groups rotated --dry-run
```

The tests must pass. The dry run must show only the study above, with `--search-space full8-0613`, `--dimensions 50`,
`--startup-trials 60` and `--trials 200`.

## 4. Run

Start it as a background task and do not poll it:

```bash
<python> campaign.py tune gadapt_0613 --dimensions 50 --groups rotated
```

- It uses one worker per CPU and keeps the computer awake.
- After an interruption, run the same command again: it resumes.
- Progress: `<python> .claude/skills/hpo-campaign/scripts/progress.py 0613-all-50d`
- The log is `results_50d_2000_gadapt-0613-all-50d-2000-shifted-rotated-area.log`; its first line must say `gadapt 0.6.13`.
- Duration: not measured. A rough guess is half a day or more on 14 cores. After 20 trials, work it out from the seconds per
  trial in the log and tell the user.

It is finished when `results/gadapt-0613-all-50d-2000-shifted-rotated-area_validation.json` exists and no `gadapt_hpo` process
is left.

## 5. Report

```bash
<python> .claude/skills/hpo-campaign/scripts/validation_summary.py results/gadapt-0613-all-50d-2000-shifted-rotated-area_validation.json --configs
```

Write `docs/RESULT_0613_50D_ROTATED.md`: the validated scores of the baseline and top 1-3 (mean log10 area gap, lower is
better), the per-function values and the configuration of the best one, the number of completed trials, the operating system,
CPU count and duration, and anything that went wrong (stalls, failed trials). Comparing the winner with the current
configurations is done on the first computer; it is not part of this task.

## 6. Return the result

Ask the user before this step. The database is ignored by `.gitignore`, so it needs `-f`; add it only now, when the study has
stopped.

```bash
git add -f results/gadapt-0613-all-50d-2000-shifted-rotated-area.db
git add results/gadapt-0613-all-50d-2000-shifted-rotated-area_validation.json docs/RESULT_0613_50D_ROTATED.md
git commit -m "GAdapt 0.6.13 tuning: rotated functions at 50 variables"
git pull --rebase
git push
```
