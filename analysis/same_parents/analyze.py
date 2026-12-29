"""Analysis of out/runs.jsonl (run.py). Score: mean log10 area gap (lower is better). All differences are paired by (function, run),
below 0 = same_parents helps.
  B32 / B128 / T254: "matched" = the random selection at the constant shares interpolated (per function and run) at the share the arm
    mutated, so that a difference is the effect of WHICH offspring are mutated, not of HOW MANY. With must_mutate False the share is exactly
    the constant, so "matched" is the random selection at the same share. "plain" = against random selection at the same requested share
    (with must_mutate True this includes the effect of mutating more).
  W (the current winners): against the random selection ("rand") and the winner unchanged ("asis"), same rate rules.
p: Wilcoxon signed-rank over the paired differences. "same" = share of the offspring whose parents count as the same.
Run from the repository root: .venv/bin/python analysis/same_parents/analyze.py [out/runs.jsonl]"""
import json
import os
import statistics as st
import sys
from collections import defaultdict

import numpy as np
from scipy.stats import wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "out", "runs.jsonl")
R = defaultdict(dict)  # (group, base) -> arm -> (problem, run) -> row
errors = 0
for line in open(path):
    r = json.loads(line)
    if "error" in r:
        errors += 1
        continue
    R[(r["group"], r["base"])].setdefault(r["arm"], {})[(r["problem"], r["run"])] = r
CONST = [10, 25, 50, 75, 100]
TOLS = ["0", "5e-09", "0.001", "0.03"]
GROUPS = ["separable", "nonseparable", "rotated"]
BASES = ["B32", "B128", "T254"]


def score(rows):
    per = defaultdict(list)
    for (p, _), r in rows.items():
        per[p].append(r["score"])
    return st.mean(st.mean(v) for v in per.values())


def pval(d):
    return wilcoxon(d).pvalue if len(d) > 5 and np.any(np.asarray(d) != 0) else float("nan")


def mean_of(rows, field):
    v = [r[field] for r in rows.values() if r.get(field) is not None]
    return st.mean(v) if v else float("nan")


def matched(cell, key, share):
    xs = [mean_of(cell[f"rand{c}"], "share") for c in CONST]
    ys = [cell[f"rand{c}"][key]["score"] for c in CONST]
    return float(np.interp(share, xs, ys))


pool_matched, pool_plain, pool_w_rand, pool_w_asis = (defaultdict(list) for _ in range(4))
print(f"{sum(len(a) for c in R.values() for a in c.values())} runs, {errors} errors")
for g in GROUPS:
    for b in BASES:
        cell = R.get((g, b))
        if not cell:
            continue
        print(f"\n== {g}, {b}; random selection: " + "  ".join(f"{c}% {score(cell[f'rand{c}']):.3f}" for c in CONST if f"rand{c}" in cell))
        print(f"   {'arm':<20}{'score':>8}{'mutated':>9}{'same':>7}  {'vs matched':>11}{'p':>9}  {'vs plain':>9}{'p':>9}")
        for s in (25, 50, 75):
            for t in TOLS:
                for m in "mn":
                    arm = f"same{s}_t{t}_{m}"
                    rows = cell.get(arm)
                    if not rows:
                        continue
                    keys = [k for k in rows if all(k in cell.get(f"rand{c}", {}) for c in CONST)]
                    dm = [rows[k]["score"] - matched(cell, k, rows[k]["share"]) for k in keys]
                    dp = [rows[k]["score"] - cell[f"rand{s}"][k]["score"] for k in keys]
                    pool_matched[(t, m)] += dm
                    pool_plain[(t, m)] += dp
                    print(f"   {arm:<20}{score(rows):8.3f}{mean_of(rows, 'share'):8.0%}{mean_of(rows, 'same'):7.0%}  "
                          f"{np.mean(dm):+11.3f}{pval(dm):9.2g}  {np.mean(dp):+9.3f}{pval(dp):9.2g}")
for g in GROUPS:
    cell = R.get((g, "W"))
    if not cell:
        continue
    print(f"\n== {g}, current winner: as is {score(cell['asis']):.3f} (mutated {mean_of(cell['asis'], 'share'):.0%}), "
          f"random selection {score(cell['rand']):.3f} (mutated {mean_of(cell['rand'], 'share'):.0%})")
    print(f"   {'arm':<20}{'score':>8}{'mutated':>9}{'same':>7}  {'vs random':>10}{'p':>9}  {'vs as is':>9}{'p':>9}")
    for t in TOLS:
        for m in "mn":
            arm = f"same_t{t}_{m}"
            rows = cell.get(arm)
            if not rows:
                continue
            keys = [k for k in rows if k in cell["rand"] and k in cell["asis"]]
            dr = [rows[k]["score"] - cell["rand"][k]["score"] for k in keys]
            da = [rows[k]["score"] - cell["asis"][k]["score"] for k in keys]
            pool_w_rand[(t, m)] += dr
            pool_w_asis[(t, m)] += da
            print(f"   {arm:<20}{score(rows):8.3f}{mean_of(rows, 'share'):8.0%}{mean_of(rows, 'same'):7.0%}  "
                  f"{np.mean(dr):+10.3f}{pval(dr):9.2g}  {np.mean(da):+9.3f}{pval(da):9.2g}")


def pooled(title, data):
    print(f"\n== pooled: {title} (mean paired difference; below 0 = same_parents better)")
    print(f"   {'tolerance':<10}{'must_mutate':<13}{'diff':>8}{'p':>10}{'better':>8}{'n':>7}")
    for t in TOLS:
        for m in "mn":
            d = data.get((t, m))
            if d:
                nz = [x for x in d if x != 0]
                better = np.mean([x < 0 for x in nz]) if nz else float("nan")
                print(f"   {t:<10}{'True' if m == 'm' else 'False':<13}{np.mean(d):+8.3f}{pval(d):10.2g}{better:8.0%}{len(d):7}")


pooled("B32/B128/T254 against random at the matched share (WHICH offspring)", pool_matched)
pooled("B32/B128/T254 against random at the same requested share (including the amount)", pool_plain)
pooled("current winners against random selection", pool_w_rand)
pooled("current winners against the winner as it is", pool_w_asis)
