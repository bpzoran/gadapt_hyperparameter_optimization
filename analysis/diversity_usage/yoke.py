from bench import *
from scipy.stats import wilcoxon
SRC={"cdec16":"cdec16|random|1","pspread":"pspread|-|1"}
if __name__=="__main__":
    t=time.time(); old=[x for f in("conf_dev.json","conf_held.json") for x in json.load(open(f))]
    sh={}
    for b,c,fn,r,g,h,a,s in old: sh.setdefault((c,b,fn),[]).append(s)       # mean share of the rule per configuration and function
    T=[]
    for b,c,fn,r,*_ in old:
        for k,v in SRC.items():
            if c==v: T.append((b,f"1|random|{np.mean(sh[(v,b,fn)])}",fn,r,3000,k))
        if c==SRC["cdec16"]: T.append((b,"lib",fn,r,3000,"lib"))
    with Pool(14) as p: res=p.map(task,[x[:5] for x in T],chunksize=2)
    new=[[b,"tuned" if x[5]=="lib" else "yoked "+x[5],*rest] for x,(b,_,*rest) in zip(T,res)]
    json.dump(old+new,open("yoke.json","w")); print(len(T),"runs %.0f s"%(time.time()-t))
    A={}
    for b,c,fn,r,g,h,a,s in old+new: A.setdefault(c,{})[(b,fn,r)]=(math.log10(max(a,1e-300)),s)
    HELD={"divall_sep","divall_rot","parent_as_rot","dvcost_rot","pmrcost_rot"}
    for x,y in [("cdec16|random|1","yoked cdec16"),("pspread|-|1","yoked pspread"),("cdec16|random|1","tuned"),("pspread|-|1","tuned"),("1|random|0.5","tuned"),("cost|random|1","tuned"),("cdec16|struct!|1","cdec16|random|1")]:
        for nm,f in(("dev",lambda b:b not in HELD),("held-out",lambda b:b in HELD),("all",lambda b:True)):
            ks=[k for k in A[x] if f(k[0])]; d=np.array([A[x][k][0]-A[y][k][0] for k in ks]); bs=sorted({k[0] for k in ks}); m=[d[[k[0]==b for k in ks]].mean() for b in bs]
            rng=np.random.default_rng(0); boot=[np.mean([rng.choice(d[[k[0]==b for k in ks]],sum(k[0]==b for k in ks)).mean() for b in bs]) for _ in range(1000)]
            print(f"{x:17s} - {y:16s} {nm:9s} mean {np.mean(m):+.3f} [{np.percentile(boot,2.5):+.2f},{np.percentile(boot,97.5):+.2f}] med {np.median(d):+.3f} better {np.mean(d<-1e-9):.0%} worse {np.mean(d>1e-9):.0%} p {wilcoxon(d).pvalue:.2g}"+("   "+" ".join(f"{b}:{v:+.2f}" for b,v in zip(bs,m)) if nm=="all" else ""))
