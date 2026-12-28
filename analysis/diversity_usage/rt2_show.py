"""Mean log10 area gap per rule (rows) and upper bound (columns), all configurations and per configuration; then the mean mutated share."""
import sys,json,math; import numpy as np
D=json.load(open(sys.argv[1])); A={};S={}
for b,c,fn,r,gap,h,ar,n,t,g in D:
    q,N=c.split("@"); A.setdefault((q,N),{}).setdefault(b,{}).setdefault(fn,[]).append(math.log10(max(ar,1e-300))); S.setdefault((q,N),[]).append(np.mean(t))
F=list(dict.fromkeys(k[0] for k in A)); NS=list(dict.fromkeys(k[1] for k in A)); B=sorted({x[0] for x in D})
m=lambda k,b: np.mean([np.mean(v) for v in A[k][b].values()])
for nm,f in [("all",lambda k: np.mean([m(k,b) for b in B]))]+[(b,lambda k,b=b: m(k,b)) for b in B]+[("share %",lambda k: 100*np.mean(S[k]))]:
    print(f"\n{nm:12s}"+"".join(f"{n:>8s}" for n in NS))
    for q in F: print(f"  {q:10s}"+"".join(f"{f((q,n)):8.2f}" if (q,n) in A else " "*8 for n in NS))
