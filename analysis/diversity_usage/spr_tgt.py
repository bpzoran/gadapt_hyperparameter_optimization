"""New seeds, default options, 50 and 20 variables. Does the diversity in the success target of adaptive_step matter?
opt05 = the library option adaptive_step_min_success_rate 0.05 (target follows the cost diversity relative to the first population), lb05 = the same with adaptive_step_diversity_lookback 50,
con05 = constant target 0.05, no diversity. v1 = adaptive_step (constant 0.2), vs / vp = spread step (real / shuffled spreads). columnar = the library's default step."""
import spr; from spr import *
_run,_base,_tg=spr.run,spr.base,AS.target_success_rate
DEF="lib:variable_columnar_diversity, random"
def task2(a):
    b,c,fn,r,off,n=a; B=2000*n
    spr.run=lambda o,g,fn,r,offset: _run(o,g,fn,r,offset,n=n,budget=B)
    def bb(name):
        g,o=_base(name)
        if c[2:]=="05" or c in("opt05","con05"): o["adaptive_step_min_success_rate"]=.05
        if c=="lb05": o["adaptive_step_diversity_lookback"]=50
        return g,o
    spr.base=bb; AS.target_success_rate=(lambda self:.05) if c=="con05" else _tg
    x=spr.task((b,"lib:adaptive_step" if c.endswith("05") else c,fn,r,off)); return (b,c)+tuple(x[2:])
CF=[DEF,"v1","vs","vp","opt05","lb05","con05"]
if __name__=="__main__":
    for n in(20,50):
        t=time.time(); T=[(b,c,fn,r,17000,n) for r in range(4 if n==20 else 3) for b in("default_sep","default_non") for fn in G[_base(b)[0]][1] for c in CF]; res=[]
        with Pool(14) as p:
            for x in p.imap(task2,T,chunksize=1):
                res.append(x)
                if len(res)%35==0: print(n,len(res),"of",len(T),"%.0f s"%(time.time()-t),flush=True)
        json.dump(res,open(f"spr_tgt{n}.json","w")); print(n,"done %.0f s"%(time.time()-t),flush=True)
