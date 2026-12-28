"""Confirms L:sr on new seeds (offset 12000): 5 screened and 5 unseen configurations. m:(x) = fixed share equal to the average share of L:sr for the same configuration and function."""
from lc import *
SC=["best_rot","divall_rot","default_sep","default_non","divall_non"]; UN=["pmrcost_rot","pmrcost_sep","sep303","pmrcost_non","non78"]
if __name__=="__main__":
    w=int(sys.argv[1])
    for part,bs in(("held",UN),("dev",SC)):
        t=time.time(); K=[(b,fn,r) for b in bs for fn in G[base(b)[0]][1] for r in range(3)]; sh={}
        with Pool(w) as p:
            a=p.map(task,[(b,c,fn,r,12000) for b,fn,r in K for c in("p:0","p:0.5","p:0.75","L:sr")],chunksize=1)
            for b,c,fn,r,_,_,_,n in a:
                if c=="L:sr": n=np.array(n).sum(0); sh.setdefault((b,fn),[]).append(n[1]/n.sum())
            a+=p.map(task,[(b,"m:(%.4f)"%np.mean(sh[b,fn]),fn,r,12000) for b,fn,r in K],chunksize=1)
        json.dump(a,open(f"lc_conf_{part}.json","w")); print(part,len(a),"runs %.0f s"%(time.time()-t),flush=True)
