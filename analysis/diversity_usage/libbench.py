"""sys.argv: old|new, set. Plain library runs, no patches."""
import sys,os; W=sys.argv[1]; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),W))
from bases import *; import time,gadapt; from multiprocessing import Pool
BS=list(STUD)[:9]+["default_sep","default_non"]
F=dict(percentage_of_mutation_candidate_solutions=100.0,population_mutation_rate="cost_diversity",population_mutation_selection="random")
CF={"tuned":{}, "cost 100%":F, "decades16 100%":{**F,"population_mutation_rate_cost_decades":16}, "decades16 100% parent":{**F,"population_mutation_selection":"parent_diversity","population_mutation_rate_cost_decades":16}}
def t(a):
    b,c,fn,r=a; g,o=base(b); o={**o,**CF[c]}
    if c!="tuned": o["number_of_mutation_candidate_solutions"]=-1
    gap,h,ar=run(o,g,fn,r,5000); return b,c+("" if c!="tuned" else " "+W),fn,r,gap,h[-8],ar,0
if __name__=="__main__":
    s=time.time(); w=sys.argv[2]
    T=[(b,"tuned",fn,r) for b in("default_sep","default_non") for fn in G[b[8:]][1] for r in range(8)] if w=="default" else [(b,c,fn,r) for b in BS for fn in G[base(b)[0]][1] for r in range(2) for c in CF if c!="tuned" or not b.startswith("default")]
    with Pool(14) as p: res=p.map(t,T,chunksize=2)
    json.dump(res,open(f"lib_{w}_{W}.json","w")); print(gadapt.__file__,len(T),"runs %.0f s"%(time.time()-s))
