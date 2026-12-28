import rt; from rt import *
def f(a):
    b,arm,fn=a
    if arm=="lbR20":                                          # the independent implementation of the first screen
        g,o=base(b); setup(o,"R20",20000,1); [setattr(*k,v) for k,v in O2.items()]; setup(o,"R20",20000,1); return a,run(o,g,fn,1,77,n=10,budget=20000)[0]
    return a,task((b,arm,fn,1,77,10))[4]
if __name__=="__main__":
    T=[(b,a,fn) for b in("default_sep","default_non","divall_sep","sep303") for fn in G[base(b)[0]][1][:3] for a in("base","Bb","R0b","R20b","lbR20","J20b","R0c","Bc","R0v","Bv","Z20c","J20c")]
    with Pool(12) as p: R=dict(p.imap(f,T,chunksize=1))
    for b in("default_sep","default_non","divall_sep","sep303"):
        F_=G[base(b)[0]][1][:3]; print(b," ".join(f"{x}={y}:{sum(R[(b,x,q)]==R[(b,y,q)] for q in F_)}/3" for x,y in[("Bb","base"),("R0b","base"),("R0c","Bc"),("R0v","Bv"),("R20b","lbR20"),("R20b","base"),("J20b","R20b"),("Z20c","J20c")]))
