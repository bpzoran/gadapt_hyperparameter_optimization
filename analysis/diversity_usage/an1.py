import numpy as np
from uplift import COLS
z=np.load("uplift.npz",allow_pickle=False); meta=z["meta"]; I={c:i for i,c in enumerate(COLS)}
from collections import defaultdict
D=defaultdict(list)
for i,(b,f,r,g) in enumerate(meta): D[b].append(z[f"a{i}"])
def up(a,y,m): 
    t=a[m&(a[:,1]==1)][:,I[y]]; c=a[m&(a[:,1]==0)][:,I[y]]
    return (t.mean()-c.mean(),t.mean(),c.mean()) if len(t)>20 and len(c)>20 else (np.nan,)*3
for y in ("win","surv","best"):
    print(f"\n=== outcome {y}: P(success) unmutated / mutated, by share of budget")
    for b,L in D.items():
        a=np.concatenate(L); s=""
        for lo,hi in ((0,.02),(.02,.05),(.05,.1),(.1,.2),(.2,.4),(.4,1.01)):
            u,t,c=up(a,y,(a[:,0]>=lo)&(a[:,0]<hi)); s+=f" {c*100:5.1f}/{t*100:5.1f}"
        print(f"{b:14s}",s)
print("\n=== uplift of mutation on 'win' (points) in the lowest / middle / highest third of the measure within the generation; last: diff low-high and z")
for m in ("q_range","q_spread","q_crank","q_dcost","q_brank","q_step","q_nn"):
    print(m)
    for y in ("win","surv"):
      for b,L in D.items():
        ds=[];cell=[[],[],[]]
        for a in L:                      # per run, so that a run is the unit
            a=a[a[:,I["noff"]]>=6]
            if len(a)<300: continue
            q=a[:,I[m]]; u=[up(a,y,mm)[0] for mm in (q<1/3,(q>=1/3)&(q<2/3),q>=2/3)]
            for k in range(3): cell[k].append(u[k])
            ds.append(u[0]-u[2])
        ds=np.array(ds); ds=ds[~np.isnan(ds)]
        if len(ds)>2: print(f"   {y:5s}{b:14s}"+" ".join(f"{np.nanmean(c)*100:6.2f}" for c in cell)+f"   diff {ds.mean()*100:+6.2f} z {ds.mean()/(ds.std(ddof=1)/len(ds)**.5+1e-12):+5.1f} pos {np.mean(ds>0):.0%}")
