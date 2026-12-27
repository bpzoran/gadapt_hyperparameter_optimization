"""Analyze the output of run_loo.py: every variant against the winner as tuned, on paired runs (same seeds and shifts).

    .venv/bin/python analysis/ablation/analyze_loo.py results/loo_<group>_20d-2000.json [...]

Per variant: the mean log10 area gap (mean over the functions of the per-function means; lower is better), its difference from the winner
(above 0: the switched-off rule helps), the paired Wilcoxon p over all runs with Holm over the variants of the file, the functions where the
variant is significantly worse / better (paired Wilcoxon per function, Holm over every function and variant of the file), the runs that reach
1e-8 and the median share of the budget used to reach 1e-8 (runs that reach it).
"""
import json
import math
import sys
from collections import defaultdict

from scipy.stats import wilcoxon


def holm(ps: list[float]) -> list[float]:
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    out, running = [1.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        out[i] = running
    return out


def p_of(a: list[float], b: list[float]) -> float:
    d = [x - y for x, y in zip(a, b)]
    return 1.0 if all(abs(x) < 1e-12 for x in d) else wilcoxon(a, b).pvalue


def analyze(path: str) -> None:
    d = json.load(open(path))
    runs = defaultdict(dict)  # variant -> (function, run) -> (log area gap, final gap, evaluations to 1e-8)
    for name, fn, r, gap, hits, area in d["runs"]:
        runs[name][(fn, r)] = (math.log10(max(area, 1e-300)), gap, hits.get("-8"))
    names = list(runs)
    base_name = d.get("base", "as tuned")  # the configuration the others are compared with
    base = runs[base_name]
    keys = sorted(base)
    functions = sorted({fn for fn, _ in keys})

    def score(v):
        return sum(sum(runs[v][(fn, r)][0] for f, r in keys if f == fn) / sum(1 for f, _ in keys if f == fn) for fn in functions) / len(functions)

    others = [n for n in names if n != base_name]
    p_all = holm([p_of([runs[n][k][0] for k in keys], [base[k][0] for k in keys]) for n in others])
    per_fn = [(n, fn, p_of([runs[n][k][0] for k in keys if k[0] == fn], [base[k][0] for k in keys if k[0] == fn])) for n in others for fn in functions]
    p_fn = dict(((n, fn), p) for (n, fn, _), p in zip(per_fn, holm([p for _, _, p in per_fn])))
    print(f"\n{d['case']}: {d.get('study', '')} trial {d.get('trial', '-')}, {len(keys) // len(functions)} runs x {len(functions)} functions, "
          f"budget {d['budget']}")
    print(f"  {'variant':38s} {'score':>7s} {'diff':>7s} {'Holm p':>8s}  {'worse / better (functions)':40s} {'1e-8':>8s} {'budget':>7s}")
    for n in names:
        s = score(n)
        solved = [v[2] for v in runs[n].values() if v[2] is not None]
        med = sorted(solved)[len(solved) // 2] / d["budget"] if solved else float("nan")
        if n == base_name:
            print(f"  {n:38s} {s:7.3f} {'':>7s} {'':>8s}  {'':40s} {len(solved):>3d}/{len(keys):<4d} {med:6.0%}")
            continue
        diff = s - score(base_name)
        sig = [(fn, sum(runs[n][(fn, r)][0] - base[(fn, r)][0] for f, r in keys if f == fn)) for fn in functions if p_fn[(n, fn)] < 0.05]
        worse = ", ".join(fn for fn, x in sig if x > 0) or "-"
        better = ", ".join(fn for fn, x in sig if x < 0) or "-"
        print(f"  {n:38s} {s:7.3f} {diff:+7.3f} {p_all[others.index(n)]:8.2g}  {(worse + ' / ' + better)[:40]:40s} "
              f"{len(solved):>3d}/{len(keys):<4d} {med:6.0%}")
    print("  per function (mean log10 area gap):")
    print("  " + " " * 38 + "".join(f"{fn[:12]:>13s}" for fn in functions))
    for n in names:
        row = [sum(runs[n][(fn, r)][0] for f, r in keys if f == fn) / sum(1 for f, _ in keys if f == fn) for fn in functions]
        print(f"  {n:38s}" + "".join(f"{x:13.2f}" for x in row))


if __name__ == "__main__":
    for p in sys.argv[1:]:
        analyze(p)
