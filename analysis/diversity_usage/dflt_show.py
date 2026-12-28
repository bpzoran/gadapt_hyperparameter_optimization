import sys,json,math; import numpy as np; from scipy.stats import wilcoxon
from dflt import SEP,NON
L=lambda g,f=1e-8: math.log10(max(g,f))
rng=np.random.default_rng(0)
def line(name,D):  # D: {problem: diffs}
    d=np.concatenate([np.array(v) for v in D.values()]); m=np.mean([np.mean(v) for v in D.values()])
    bt=np.percentile([np.mean([rng.choice(v,len(v)).mean() for v in D.values()]) for _ in range(1000)],[2.5,97.5]); p=wilcoxon(d).pvalue if np.any(abs(d)>1e-12) else 1
    print(f"  {name:34s} {m:+.2f} [{bt[0]:+.2f}, {bt[1]:+.2f}]  better/worse {int((d<-1e-9).sum()):3d}/{int((d>1e-9).sum()):3d}  p={p:.1g}")
def grp(x): return "rotated" if "rot" in x["tr"] else "separable" if x["fn"] in SEP else "non-separable"
for part in sys.argv[1:]:
    X=json.load(open(f"dflt_{part}.json")); K={(x["ex"],x["n"],x["tr"],x["fn"],x["r"],x["arm"]):x for x in X}
    for ex in sorted({x["ex"] for x in X}):
        for n in sorted({x["n"] for x in X}):
            print(f"\n== {part} {ex} {n} variables: difference to the defaults in log10 gap (gap floored at 1e-8)")
            M=("area","final","at 5%","at 10%","at 25%") if part in("small","big") else ("final",)
            for arm in("LC","AS","LC+AS"):
                for me in M:
                    f={"area":lambda x:math.log10(x["area"]),"final":lambda x:L(x["gap"]),"at 5%":lambda x:L(x["at"][0]),"at 10%":lambda x:L(x["at"][1]),"at 25%":lambda x:L(x["at"][2])}[me]; D={}; Gp={}
                    for (e,m,tr,fn,r,a),x in K.items():
                        if e==ex and m==n and a==arm:
                            d=f(x)-f(K[e,m,tr,fn,r,"D"]); D.setdefault((tr,fn),[]).append(d); Gp.setdefault(grp(x),[]).append(d)
                    if not D: continue
                    line(f"{arm} {me}",D)
                    if me in("area","final") and me==M[0]: print("       ",{g:round(float(np.mean(v)),2) for g,v in Gp.items()})
            if part=="exit": print("  runs that hit the cap (no exit)",{a:"%d of %d"%(sum(x["calls"]>=5000*n for k,x in K.items() if k[0]==ex and k[1]==n and k[-1]==a),sum(k[0]==ex and k[1]==n and k[-1]==a for k in K)) for a in("D","LC","AS","LC+AS")}); print("  median evaluations",{a:int(np.median([x["calls"] for k,x in K.items() if k[0]==ex and k[1]==n and k[-1]==a])) for a in("D","LC","AS","LC+AS")})
            if part in("small","big"):
                D={}
                for (e,m,tr,fn,r,a),x in K.items():
                    if e==ex and m==n and a=="LC+AS": D.setdefault((tr,fn),[]).append(math.log10(x["area"])-math.log10(K[e,m,tr,fn,r,"LC"]["area"]))
                line("LC+AS against LC, area",D)
            A=[a for a in("D","LC","AS","LC+AS") if any(k[-1]==a for k in K)]
            print("  median final gap:"); 
            for tr in sorted({x["tr"] for x in X}):
                for fn in SEP+NON: print(f"    {tr[7:] or 'shifted':9s}{fn:26s}"+" ".join("%s %.0e "%(a,np.median([x['gap'] for k,x in K.items() if k[:4]==(ex,n,tr,fn) and k[-1]==a])) for a in A))
