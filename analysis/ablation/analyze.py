import json, sys, math, statistics as st
from scipy.stats import wilcoxon
d = json.load(open(sys.argv[1])); B = d["budget"]; L = d["levels"]
runs = {}
for name, fn, r, gap, hits in d["runs"]:
    runs.setdefault(name, {})[(fn, r)] = (gap, {int(k): v for k, v in hits.items()})
names = list(d["configs"])
fns = sorted({k[0] for k in runs[names[0]]}, key=lambda f: [x[1] for x in d["runs"]].index(f))
def ht(h, lv): return h[lv] if h[lv] is not None else B   # not reached -> budget
print("median % of budget to first reach each level, all 5 functions pooled (50 runs)")
print(f"{'config':40s}" + "".join(f"{'1e%d' % l:>7s}" for l in L) + "  solved")
for n in names:
    v = runs[n].values()
    print(f"{n:40s}" + "".join(f"{100*st.median(ht(h,l) for _,h in v)/B:7.1f}" for l in L) + f"  {sum(g<=1e-8 for g,_ in v)}/50")
def phase(n, a, b):  # evaluations spent going from level a to level b (log10)
    return {k: ht(h, b) - ht(h, a) for k, (_, h) in runs[n].items()}
print("\npaired comparison (same seeds): median ratio parent_diversity / no parent_diversity, Wilcoxon p")
for x, y in [(names[1], names[0]), (names[2], names[3])]:
    print(f"\n{x}  vs  {y}")
    for a, b, lab in [(2, 0, "1e2 -> 1e0"), (0, -4, "1e0 -> 1e-4"), (-4, -8, "1e-4 -> 1e-8"), (2, -8, "total to 1e-8")]:
        px, py = phase(x, a, b), phase(y, a, b)
        ks = sorted(px); r = [px[k] / py[k] for k in ks if py[k] > 0]
        p = wilcoxon([px[k] for k in ks], [py[k] for k in ks]).pvalue
        per = {f: round(st.median(px[k] / py[k] for k in ks if k[0] == f and py[k] > 0), 2) for f in fns}
        print(f"  {lab:14s} ratio {st.median(r):5.2f}  p={p:.3g}   per function {per}")
