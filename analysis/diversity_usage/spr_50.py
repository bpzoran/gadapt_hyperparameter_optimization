"""50 variables, 100,000 evaluations, default options: does the spread help where adaptive_step has too few updates per variable? columnar = the default step (a diversity step)."""
import spr; from spr import *
_run=spr.run
def r50(o,g,fn,r,offset): return _run(o,g,fn,r,offset,n=50,budget=100000)
def t50(a): spr.run=r50; return spr.task(a)
CF=["lib:variable_columnar_diversity, random","v1","vs","vp","gs","g1","lib:cost_diversity, random"]
if __name__=="__main__":
    t=time.time(); T=[(b,c,fn,r,16000) for r in range(3) for b in("default_sep","default_non") for fn in G[base(b)[0]][1] for c in CF]; res=[]
    with Pool(14) as p:
        for x in p.imap(t50,T,chunksize=1):
            res.append(x)
            if len(res)%35==0: print(len(res),"of",len(T),"%.0f s"%(time.time()-t),flush=True)
    json.dump(res,open("spr_50.json","w")); print("done %.0f s"%(time.time()-t))
