from bench import *
from scipy.stats import wilcoxon
def pooled(files,ref,seeds=99):
    A={}
    for f in files:
        for b,c,fn,r,gap,h,ar,sh in json.load(open(f)):
            if r<seeds: A.setdefault(c,{})[(b,fn,r)]=(math.log10(max(ar,1e-300)),sh)
    bs=sorted({k[0] for k in A[ref]}); print(f"{'':16s} pooled diff   med better      p  | diff per base:"," ".join(f"{b[:13]:>13s}" for b in bs)," mutated")
    for c,v in A.items():
        ks=[k for k in v if k in A[ref]]; d=np.array([v[k][0]-A[ref][k][0] for k in ks]); bb=np.array([k[0] for k in ks])
        p=wilcoxon(d).pvalue if np.any(abs(d)>1e-12) else 1
        print(f"{c:16s} {np.mean([d[bb==b].mean() for b in bs if (bb==b).any()]):+7.3f} {np.median(d):+7.3f} {np.mean(d<-1e-9):4.0%} {p:9.1g} |                "," ".join(f"{d[bb==b].mean():+13.2f}" if (bb==b).any() else " "*13 for b in bs),f"  {np.mean([v[k][1] for k in ks]):4.0%}  n{len(d)}")
BS=["default_sep","default_non","divall_non","pmrcost_non","pmrcol_as_non"]
SETS={"rate":[f"{r}|random|1" for r in("cost","dec8","cdec16","look20","stag","inv")]+[f"{r}|random|0.5" for r in("cost","dec8","inv")],
"b2a":["cdec10|random|1","cdec24|random|1","cdec16|random|0.7","cdec16|struct!|1"],
"b2b":["pdec8|-|1","pdec16|-|1","pcdec16|-|1","pspread|-|1"],
"sel":["1|random|0.5"]+[f"1|{s}|0.5" for s in("struct!","cost!","costhi!","both!","spread!","step!","good!","bad!")]}
if __name__=="__main__":
    w=sys.argv[1]; go(BS+["pmrcost_sep"]*(w!="sel"),SETS[w],2,1000,f"scr_{w}.json")
