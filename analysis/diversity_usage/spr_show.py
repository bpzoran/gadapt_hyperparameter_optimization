"""Usage: spr_show.py <files,comma separated> <references,comma separated>. Mean log10 area gap over the configurations, negative = better than the reference."""
import sys,json,math; import numpy as np; from scipy.stats import wilcoxon
A={};N={}
for f in sys.argv[1].split(","):
    for b,c,fn,r,gap,h,ar,n in json.load(open(f)):
        A.setdefault(c,{})[(b,fn,r)]=math.log10(max(ar,1e-300))
        if n: N.setdefault(c,[]).append((b,n))
rng=np.random.default_rng(0)
for ref in sys.argv[2].split(";"):
    bs=sorted({k[0] for k in A[ref]}); print(f"\nreference {ref:24s} diff [95 % interval]      median better       p   "+" ".join(f"{b[:12]:>12s}" for b in bs))
    for c,v in A.items():
        ks=[k for k in v if k in A[ref]]
        if c==ref or not ks: continue
        P={}                                             # {configuration: {function: differences}}
        for k in ks: P.setdefault(k[0],{}).setdefault(k[1],[]).append(v[k]-A[ref][k])
        d=np.array([x for q in P.values() for y in q.values() for x in y])
        m=lambda S: np.mean([np.mean([np.mean(y) for y in q.values()]) for q in S.values()])
        bt=np.percentile([m({b:{fn:rng.choice(y,len(y)) for fn,y in q.items()} for b,q in P.items()}) for _ in range(1000)],[2.5,97.5]); p=wilcoxon(d).pvalue if np.any(abs(d)>1e-12) else 1
        print(f"  {c:32s} {m(P):+.2f} [{bt[0]:+.2f}, {bt[1]:+.2f}] {np.median(d):+8.3f} {np.mean(d<-1e-9):5.0%} {p:9.1g}  "+" ".join(f"{m({0:P[b]}):+12.2f}" if b in P else " "*12 for b in bs))
print("\nsuccess rate per quarter of the budget; median log10 factor / log10 spread at 25 % and 75 %")
for c,L in N.items():
    n=sum(np.array(x["n"]) for _,x in L); g=lambda t,i: np.median([x["log"][str(t)][i] for _,x in L if str(t) in x["log"]])
    print(f"  {c:5s}"," ".join("%5.1f%%"%(100*a/max(k,1)) for a,k in n),"   %.1f / %.1f   %.1f / %.1f"%(g(1,0),g(1,1),g(3,0),g(3,1)))
