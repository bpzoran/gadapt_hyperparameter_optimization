"""Analysis of out/runs.jsonl (run.py). Score: mean log10 area gap (lower is better), the mean over the functions of a group of the mean
over the runs. Every adaptive rule is compared on the same seeds with
  - "matched": the constant shares interpolated (linearly in the share, per function and run) at the share the rule mutated in that run,
    so a difference is the effect of WHEN the rule mutates, not of HOW MUCH;
  - "best const": the constant share with the best score in that group and base (chosen on the same runs, so slightly optimistic).
p: Wilcoxon signed-rank over the paired (function, run) differences.
Run from the repository root: .venv/bin/python analysis/rate_rules/analyze.py [out/runs.jsonl]"""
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
CONST = ["const10", "const25", "const50", "const75", "const100"]
GROUPS = ["separable", "nonseparable", "rotated", "stagnating"]
BASES = ["B32", "B128", "T254"]
ORDER = CONST + ["random", "cost", "columnar", "cdec8", "cdec16", "costlb5", "costlb20", "collb5", "collb20", "stag"]


def score(rows):
    """mean over the functions of the mean over the runs"""
    per = defaultdict(list)
    for (p, _), r in rows.items():
        per[p].append(r["score"])
    return st.mean(st.mean(v) for v in per.values())


def matched(arms, key, share):
    pts = sorted((arms[c][key]["share"], arms[c][key]["score"]) for c in CONST if key in arms[c])
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    return float(np.interp(share, xs, ys))


def p_value(d):
    d = np.asarray(d)
    return wilcoxon(d).pvalue if np.any(np.abs(d) > 1e-12) else 1.0


summary = defaultdict(list)  # arm -> differences vs matched, every group and base
print(f"{sum(len(rows) for a in R.values() for rows in a.values())} runs, {errors} errors\n")
for g in GROUPS:
    for b in BASES:
        arms = R.get((g, b))
        if not arms or any(c not in arms for c in CONST):
            continue
        keys = sorted(set.intersection(*(set(v) for v in arms.values())))
        if not keys:
            continue
        arms = {a: {k: v[k] for k in keys} for a, v in arms.items()}
        best = min(CONST, key=lambda c: score(arms[c]))
        print(f"== {g}, {b} ({len(keys)} function-runs); best constant: {best} {score(arms[best]):.3f}")
        print(f"   {'rule':<10}{'score':>8}{'share':>7}  {'share per quarter':<23}{'vs matched':>11}{'p':>8}{'vs best const':>15}{'p':>8}")
        for a in [x for x in ORDER if x in arms]:
            rows = arms[a]
            sh = st.mean(r["share"] for r in rows.values())
            qs = [st.mean(r["quarters"][q] for r in rows.values() if r["quarters"][q] is not None) for q in range(4)]
            line = f"   {a:<10}{score(rows):8.3f}{sh:7.0%}  {' '.join(f'{q:4.0%}' for q in qs):<23}"
            if a not in CONST:
                dm = [rows[k]["score"] - matched(arms, k, rows[k]["share"]) for k in keys]
                db = [rows[k]["score"] - arms[best][k]["score"] for k in keys]
                summary[a].extend(dm)
                line += f"{np.mean(dm):+11.3f}{p_value(dm):8.2g}{np.mean(db):+15.3f}{p_value(db):8.2g}"
            print(line)
        print()
print("== all groups and bases: rule against the matched constant (mean difference of the paired runs; below 0 = the timing helps)")
for a in [x for x in ORDER if x in summary]:
    d = summary[a]
    print(f"   {a:<10}{np.mean(d):+8.3f}  p {p_value(d):.2g}  better in {np.mean(np.asarray(d) < -1e-9):.0%} of {len(d)} runs")

# Robustness: the best constant share differs from base to base, so a rule that is never far from it would be worth having even if it
# never beats it. Regret = score of the arm - score of the best constant of that group and base (0 = as good as the best constant).
print("\n== regret against the best constant of each group and base (mean and worst over the groups x bases; 0 = as good)")
cells = [(g, b) for g in GROUPS for b in BASES if (g, b) in R]
print("   rule        mean  worst   " + "  ".join(f"{g[:4]}/{b:<4}" for g, b in cells))
for arm in ORDER:
    reg = []
    for g, b in cells:
        best = min(score(R[(g, b)][c]) for c in CONST)
        reg.append(score(R[(g, b)][arm]) - best)
    print(f"   {arm:<10} {st.mean(reg):+.3f} {max(reg):+.3f}   " + "  ".join(f"{x:+9.3f}" for x in reg))
