import json, sys, math, statistics as st
from scipy.stats import wilcoxon
d = json.load(open(sys.argv[1])); B = d["budget"]; L = d["levels"]
R = {}
for name, fn, r, gap, hits, area in d["runs"]:
    R.setdefault(name, {})[(fn, r)] = (gap, {int(k): (v if v is not None else B) for k, v in hits.items()}, area)
names = list(d["configs"]); base = names[0]
fns = list(dict.fromkeys(x[1] for x in d["runs"]))
lg = lambda v: math.log10(max(v, 1e-300))
print("area score (mean log10, lower is better) per function, and runs solved to 1e-8")
print(f"{'config':45s}" + "".join(f"{f[:10]:>12s}" for f in fns) + f"{'overall':>9s}{'solved':>8s}{'p vs base':>11s}")
for n in names:
    per = {f: st.mean(lg(R[n][(f, r)][2]) for r in range(10)) for f in fns}
    ks = sorted(R[n]); p = "" if n == base else f"{wilcoxon([lg(R[n][k][2]) for k in ks], [lg(R[base][k][2]) for k in ks]).pvalue:11.3g}"
    print(f"{n:45s}" + "".join(f"{per[f]:12.2f}" for f in fns) + f"{st.mean(per.values()):9.3f}{sum(R[n][k][0] <= 1e-8 for k in ks):5d}/50{p}")
print("\nunsolved runs: final gaps")
for n in names:
    u = [(k[0], f"{R[n][k][0]:.1e}") for k in sorted(R[n]) if R[n][k][0] > 1e-8]
    if u: print(f"  {n}: {u}")
print("\nmedian % of budget to first reach each level (50 runs)")
print(f"{'config':45s}" + "".join(f"{'1e%d' % l:>6s}" for l in L))
for n in names:
    print(f"{n:45s}" + "".join(f"{100*st.median(h[l] for _, h, _ in R[n].values())/B:6.1f}" for l in L))
print("\nphase time ratio vs as tuned (median over paired runs), Wilcoxon p")
for n in names[1:]:
    out = []
    for a, b in [(2, 0), (0, -4), (-4, -8)]:
        ks = sorted(R[n]); x = [R[n][k][1][b] - R[n][k][1][a] for k in ks]; y = [R[base][k][1][b] - R[base][k][1][a] for k in ks]
        out.append(f"1e{a}->1e{b}: {st.median(u / v for u, v in zip(x, y) if v > 0):.2f} (p={wilcoxon(x, y).pvalue:.2g})")
    print(f"  {n:45s} " + "  ".join(out))
