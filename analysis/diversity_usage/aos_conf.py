"""Confirmation. argv: part name, workers, bases (comma separated). Stage 1: lib, uni, imp, adaptive_step alone.
Stage 2 (matched control): fixed mix with the average shares of 'imp' for the same configuration and function (mean over the seeds)."""
from aos import *
SEEDS,OFF=4,9000
if __name__=="__main__":
    part,w,bs=sys.argv[1],int(sys.argv[2]),sys.argv[3].split(","); t=time.time()
    K=[(b,fn,r) for b in bs for fn in G[base(b)[0]][1] for r in range(SEEDS)]
    with Pool(w) as p:
        a=p.map(task,[(b,c,fn,r,OFF) for b,fn,r in K for c in("B:lib","B:uni","B:imp","alone:adaptive_step")],chunksize=1)
        sh={}
        for b,c,fn,r,_,_,_,n in a:
            if c=="B:imp": n=np.array(n).sum(0); sh.setdefault((b,fn),[]).append(n/n.sum())
        a+=p.map(task,[(b,"B:mix(%s)"%",".join("%.4f"%x for x in np.mean(sh[b,fn],0)),fn,r,OFF) for b,fn,r in K],chunksize=1)
    json.dump(a,open(f"aos_conf_{part}.json","w")); print(part,len(a),"runs %.0f s"%(time.time()-t))
