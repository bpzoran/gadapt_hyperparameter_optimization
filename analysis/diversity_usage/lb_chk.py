"""Checks (4,000 evaluations): patches with the first population as the reference (K larger than the run) must give bit-identical runs to the library."""
import lb; from lb import *
def one(a):
    b,arm,fn=a; g,o=base(b); setup(o,arm if arm!="lib" else "base",4000,1)
    if arm=="lib": reset()
    if arm=="libT": pass
    return b,arm,fn,run(o,g,fn,1,77,n=10,budget=4000)[0]
if __name__=="__main__":
    BS=["default_sep","default_non","divall_sep","divall_non","sep303","non78"]
    T=[(b,a,fn) for b in BS for fn in G[base(b)[0]][1][:3] for a in("lib","base","W999999","S999999","R999999","N999999","X999999","A999999","W20","S20","R20","N20","X20","A20")]
    T+=[(b,a,fn) for b in("default_sep","default_non") for fn in G[base(b)[0]][1][:3] for a in("con5","con20","v1","T0","T999999","Q0","Q999999","Q20","P20","T20","I20")]
    with Pool(12) as p: R={(b,a,f):x for b,a,f,x in p.imap(one,T,chunksize=2)}
    for b in BS:
        fs=G[base(b)[0]][1][:3]; print(b," ".join(f"{a}:{sum(R[(b,a,f)]==R[(b,'lib',f)] for f in fs)}/3" for a in("base","W999999","S999999","R999999","N999999","X999999","A999999","W20","S20","R20","N20","X20","A20")))
    for b in("default_sep","default_non"):
        fs=G[base(b)[0]][1][:3]; e=lambda x,y: f"{x}={y}:{sum(R[(b,x,f)]==R[(b,y,f)] for f in fs)}/3"
        print(b,e("con20","v1"),e("T0","T999999"),e("Q0","Q999999"),e("T0","con5"),e("Q20","P20"),e("Q20","T20"),e("I20","T20"))
