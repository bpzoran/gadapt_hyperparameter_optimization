"""Confirms the rule 'cst' on the seeds of aos_conf.py (offset 9000, not used to choose it) with its matched fixed mix; the other variants are read from aos_conf_*.json."""
from aos2 import *
BS=DEV+["pmrcost_sep","pmrcost_non","non78","pmrcol_as_non","divall_rot"]
if __name__=="__main__":
    K=[(b,fn,r) for b in BS for fn in G[base(b)[0]][1] for r in range(4)]; w=int(sys.argv[1])
    a=par([(b,"B:cst",fn,r,9000) for b,fn,r in K],task2,w,"aos2_conf1.json"); sh={}
    for b,c,fn,r,_,_,_,n in a: n=np.array(n).sum(0); sh.setdefault((b,fn),[]).append(n/n.sum())
    par([(b,"B:mixcst(%s)"%",".join("%.4f"%x for x in np.mean(sh[b,fn],0)),fn,r,9000) for b,fn,r in K],task2,w,"aos2_conf2.json")
