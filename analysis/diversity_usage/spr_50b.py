"""Controls for spr_50.py on the same seeds (paired). opt05 = adaptive_step with the library option adaptive_step_min_success_rate 0.05."""
import spr; from spr import *; import spr_50
_base=spr.base
def b05(n): g,o=_base(n); o["adaptive_step_min_success_rate"]=.05; return g,o
def tb(a):
    b,c,fn,r,off=a; spr.base=b05 if c=="opt05" else _base
    x=spr_50.t50((b,"lib:adaptive_step" if c=="opt05" else c,fn,r,off)); return (b,c)+tuple(x[2:])
CF=["vn1","vn2","vm","opt05"]
if __name__=="__main__":
    t=time.time(); T=[(b,c,fn,r,16000) for r in range(3) for b in("default_sep","default_non") for fn in G[base(b)[0]][1] for c in CF]; res=[]
    with Pool(14) as p:
        for x in p.imap(tb,T,chunksize=1):
            res.append(x)
            if len(res)%30==0: print(len(res),"of",len(T),"%.0f s"%(time.time()-t),flush=True)
    json.dump(res,open("spr_50b.json","w")); print("done %.0f s"%(time.time()-t))
