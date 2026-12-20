"""Progress of the tuning studies: trials done, running, best score, and whether the top 3 were validated.

Run from the repository root:  .venv/bin/python .claude/skills/hpo-campaign/scripts/progress.py [SUBSTRING ...]
With substrings, only the studies whose name contains one of them (e.g. "20d-2000", "pygad", "div-"). Default: "20d-2000".
"""
import glob
import os
import sys

import optuna

optuna.logging.set_verbosity(optuna.logging.ERROR)
patterns = sys.argv[1:] or ["20d-2000"]
rows = []
for db in sorted(glob.glob("results/*.db"), key=os.path.getmtime):
    name = os.path.basename(db)[:-3]
    if not any(p in name for p in patterns):
        continue
    url = f"sqlite:///{db}"
    try:
        names = optuna.get_all_study_names(url)
        if not names:
            rows.append((name, "0", "0", "-", "no study yet"))
            continue
        study = optuna.load_study(study_name=names[0], storage=url)
    except Exception as error:  # a database being created right now
        rows.append((name, "?", "?", "?", f"unreadable: {error}"))
        continue
    trials = study.get_trials(deepcopy=False)
    done = [t for t in trials if t.state == optuna.trial.TrialState.COMPLETE]
    running = sum(t.state == optuna.trial.TrialState.RUNNING for t in trials)
    best = f"{min(t.value for t in done):.3f} (trial {min(done, key=lambda t: t.value).number})" if done else "-"
    validated = "validated" if os.path.exists(f"results/{name}_validation.json") else ""
    rows.append((name, str(len(done)), str(running), best, validated))
width = max((len(r[0]) for r in rows), default=10)
print(f"{'study':{width}s}  {'done':>5s} {'run':>4s}  {'best':18s} ")
for r in rows:
    print(f"{r[0]:{width}s}  {r[1]:>5s} {r[2]:>4s}  {r[3]:18s} {r[4]}")
for log in sorted(glob.glob("results_20d_2000*queue*.log")):
    with open(log) as f:
        tail = f.read().splitlines()[-3:]
    print(f"\n{log}:\n  " + "\n  ".join(tail))
