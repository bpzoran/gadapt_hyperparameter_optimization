# how the population measures move over a run (from the embedded experiment) and how many offspring have identical parents
import numpy as np
from uplift import COLS
z=np.load("uplift.npz"); meta=z["meta"]; I={c:i for i,c in enumerate(COLS)}
from collections import defaultdict
D=defaultdict(list)
for i,(b,f,r,g) in enumerate(meta): D[b].append(z[f"a{i}"])
B=(0,.01,.02,.05,.1,.2,.4,.7,1.01)
for m in ("lin","dec","rng"):
    print(m,"at share of budget",B[:-1])
    for b,L in D.items():
        a=np.concatenate(L); print(f"  {b:14s}"," ".join(f"{np.median(a[(a[:,0]>=lo)&(a[:,0]<hi)][:,I[m]]):8.1e}" for lo,hi in zip(B,B[1:])))
print("share of offspring: parents truly identical | structural diversity rounded to 8 decimals = 0")
for b,L in D.items():
    a=np.concatenate(L); print(f"  {b:14s} {np.mean(a[:,I['same']]==1):6.1%} | {np.mean(np.round(a[:,I['s_range']],8)==0):6.1%}   by budget:"," ".join(f"{np.mean(a[(a[:,0]>=lo)&(a[:,0]<hi)][:,I['same']]==1):.0%}/{np.mean(np.round(a[(a[:,0]>=lo)&(a[:,0]<hi)][:,I['s_range']],8)==0):.0%}" for lo,hi in zip(B,B[1:])))
