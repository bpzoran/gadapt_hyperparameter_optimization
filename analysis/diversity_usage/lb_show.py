"""lb_show.py <files> "<reference;reference>" [arms]: mean log10 area gap against the reference (negative = better), bootstrap 95 % interval, Wilcoxon; then the mean success target or mutated share per quarter of the run."""
import sys,json,math; import numpy as np; from scipy.stats import wilcoxon
A={};T={};G=[]
for f in sys.argv[1].split(","):
    for b,c,fn,r,gap,h,ar,n,t,g in json.load(open(f)):
        A.setdefault(c,{})[(b+f"/{n}",fn,r,f)]=math.log10(max(ar,1e-300)); T.setdefault(c,[]).append(t); G.append(g)
only=sys.argv[3].split(",") if len(sys.argv)>3 else None; rng=np.random.default_rng(0)
for ref in sys.argv[2].split(";"):
    bs=sorted({k[0] for k in A[ref]}); print(f"\nagainst {ref:8s} diff [95 % interval]    median better      p  pairs "+" ".join(f"{b[-13:]:>13s}" for b in bs))
    for c,v in A.items():
        ks=[k for k in v if k in A[ref]]
        if c==ref or not ks or (only and c not in only): continue
        P={}
        for k in ks: P.setdefault(k[0],{}).setdefault(k[1],[]).append(v[k]-A[ref][k])
        d=np.array([x for q in P.values() for y in q.values() for x in y]); m=lambda S: np.mean([np.mean([np.mean(y) for y in q.values()]) for q in S.values()])
        bt=np.percentile([m({b:{fn:rng.choice(y,len(y)) for fn,y in q.items()} for b,q in P.items()}) for _ in range(1000)],[2.5,97.5]); p=wilcoxon(d).pvalue if np.any(abs(d)>1e-12) else 1
        print(f"  {c:7s} {m(P):+.2f} [{bt[0]:+.2f}, {bt[1]:+.2f}] {np.median(d):+7.3f} {np.mean(d<-1e-9):5.0%} {p:8.1g} {len(d):4d}  "+" ".join(f"{m({0:P[b]}):+13.2f}" if b in P else " "*13 for b in bs))
print("\ngenerations: median",int(np.median(G)),"\nmean success target or mutated share per quarter of the budget")
for c,L in T.items():
    if np.any(L): print(f"  {c:7s}"," ".join("%5.1f%%"%(100*x) for x in np.mean(L,axis=0)))
