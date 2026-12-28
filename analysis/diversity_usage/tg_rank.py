"""Mean log10 area gap per arm, best first; the part per configuration; median over the runs; difference to the best constant target (paired, 95 % bootstrap)."""
import sys,json,math; import numpy as np
D=json.load(open(sys.argv[1])); A={};T={}
for b,c,fn,r,gap,h,ar,n,t,g in D: A.setdefault(c,{})[(b,fn,r)]=math.log10(max(ar,1e-300)); T.setdefault(c,[]).append(t)
m={c:np.mean(list(v.values())) for c,v in A.items()}; ref=min((c for c in m if c[:3]=="con"),key=m.get); rng=np.random.default_rng(0); B=sorted({k[0] for k in A[ref]}); print("reference",ref," ",*B)
for c in sorted(m,key=m.get):
    d=np.array([A[c][k]-A[ref][k] for k in A[c]]); q=np.percentile([rng.choice(d,len(d)).mean() for _ in range(1000)],[2.5,97.5])
    print(f"  {c:12s} {m[c]:6.2f} "+" ".join(f"{np.mean([v for k,v in A[c].items() if k[0]==b]):6.2f}" for b in B)+f"  median {np.median(list(A[c].values())):6.2f}   {d.mean():+.2f} [{q[0]:+.2f}, {q[1]:+.2f}] med {np.median(d):+.2f} better {np.mean(d<-1e-9):4.0%}  target "+" ".join("%4.1f"%(100*x) for x in np.mean(T[c],axis=0)))
