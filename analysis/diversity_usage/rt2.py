"""K tuned together with number_of_mutation_candidate_solutions (the upper bound). Arm = <arm of rt.py>@<N> (bound N) or @x<f> (f times the bound of the configuration). The bound applies to every rule of the configuration;
the number is never more than the offspring. R0b = the library's rule, k100b = no diversity: always the bound itself (both diversity rules replaced)."""
import rt; from rt import *
from gadapt.operations.mutation.population_mutation.base_candidate_solution_mutation_rate_determinator import BaseCandidateSolutionMutationRateDeterminator as BD
_g=BD.get_number_of_mutation_candidate_solutions; BND={}
def bound(self,population,m):
    x=BND["v"]; m=max(1,round(m*float(x[1:]))) if x[0]=="x" else int(x); off=sum(1 for c in population if math.isnan(c.cost_value) and not c.is_immigrant and c.population_generation==population.population_generation)
    return min(_g(self,population,m),off)
def task2(a):
    b,arm,fn,r,off,n=a; q,BND["v"]=arm.split("@"); BD.get_number_of_mutation_candidate_solutions=bound
    x=rt.task((b,q,fn,r,off,n)); return (b,arm)+tuple(x[2:])
def go2(bs,arms,seeds,off,n,out,w=14):
    t=time.time(); T=[(b,a,fn,r,off,n) for r in range(seeds) for b in bs for fn in G[base(b)[0]][1] for a in arms]; res=[]
    with Pool(w) as p:
        for x in p.imap(task2,T,chunksize=1):
            res.append(x)
            if len(res)%100==0: print(out,len(res),"of",len(T),"%.0f s"%(time.time()-t),flush=True)
    json.dump(res,open(out,"w")); print(out,len(T),"runs done %.0f s"%(time.time()-t),flush=True)
FORMS=["R0b","R5b","R20b","R100b","R500b"]; NS=(2,4,8,12,16,24,32)
def chk(a): return a,(rt.task if "@" not in a[1] else task2)(a)[4]
if __name__=="__main__":
    if sys.argv[1]=="chk":
        T=[(b,x,fn,1,77,10) for b in("default_sep","default_non","pmrcost_sep","pmrcost_non") for fn in G[base(b)[0]][1][:3] for x in(["Bb@x1","R20b@x1","R20b@x2","R0b@x1"]+(["R0b@8","k100b@8","k50b@16"] if b[0]=="d" else []))]
        T0=[(b,x,fn,1,77,10) for b in("default_sep","default_non","pmrcost_sep","pmrcost_non") for fn in G[base(b)[0]][1][:3] for x in("base","R20b")]
        with Pool(7) as p,Pool(7) as p2: r1=p.map_async(chk,T,1); r2=p2.map_async(chk,T0,1); R={(a[0],a[1],a[2]):v for a,v in r1.get()+r2.get()}
        for b in("default_sep","default_non","pmrcost_sep","pmrcost_non"):
            F_=G[base(b)[0]][1][:3]; print(b," ".join(f"{x}={y}:{sum(R[(b,x,f)]==R[(b,y,f)] for f in F_)}/3" for x,y in[("Bb@x1","base"),("R0b@x1","base"),("R20b@x1","R20b"),("R20b@x2","R20b@x1"),("R0b@8","base"),("k100b@8","k50b@16")] if (b,x,F_[0]) in R))
    if sys.argv[1]=="tune":
        go2(["default_sep","default_non"],[f"{f}@{n}" for f in FORMS for n in NS]+[f"k100b@{n}" for n in NS[:5]],3,51000,20,"rt2_tuneD.json")
        go2(["pmrcost_sep","pmrcost_non"],[f"{f}@x{m}" for f in("R0b","R20b","R200b","k100b") for m in(.5,1,2,4,8)],2,51000,20,"rt2_tuneT.json")
