"""Embedded randomised experiment: each offspring is mutated with p=0.5 (coin flip); all candidate measures are logged before the mutation."""
import time; from multiprocessing import Pool; from bases import *
from gadapt.execution.ga_executor import GAExecutor
from gadapt.operations.crossover.base_crossover import BaseCrossover
ROWS=[]; ST={}
_mp=BaseCrossover._mate_pair
def mate_pair(self,m,f,pop):
    a,b=_mp(self,m,f,pop); a._par=b._par=(m,f); return a,b
_fc=GAExecutor.find_costs
def V(cs): return np.array([[g.value for g in c] for c in cs],float)
def find_costs(self):
    pend=ST.pop("pend",None); _fc(self); p=self.population
    ev=p.number_of_evaluations
    if pend:
        worst=pend["costs"][-1]; best=pend["costs"][0]
        for c,mut,feat in pend["rows"]:
            y=c.cost_value
            if math.isnan(y): continue
            ROWS.append([ev/ST["B"],mut,y<feat[0],y<best,y<worst]+feat[1:]+pend["pop"])
    ST["log"]= "sd0" not in ST or ST["R"].random()<ST["p"]
    if not ST["log"]: return
    kept=[c for c in p]; costs=np.sort([c.cost_value for c in kept]); X=V(kept)
    ST["sd"]=X.std(0); ST["costs"]=costs; ST["X"]=X
    if "sd0" not in ST: ST["sd0"]=X.std(0); ST["rng0"]=max(costs[-1]-costs[0],1e-300); ST["dv"]=[(d.min_value,d.max_value) for d in p.options.decision_variables]
def mutate(self):
    try: _mutate(self)
    finally:
        for c in self.population: c._par=None
def _mutate(self):
    p=self.population
    off=[c for c in p if math.isnan(c.cost_value) and not c.is_immigrant and c.population_generation==p.population_generation]
    if not off: return
    mu=self.population_mutator; mu.population=p
    flip=[random.random()<0.5 for _ in off]
    lo=np.array([a for a,b in ST["dv"]]); R=np.array([b-a for a,b in ST["dv"]])
    ST["p"]=min(1,150*len(off)/ST["B"])
    if not ST["log"]:
        mu._mutate_population([c for c,f in zip(off,flip) if f]); return
    M=V([c._par[0] for c in off]); F=V([c._par[1] for c in off]); O=V(off); sd=np.maximum(ST["sd"],1e-300); costs=ST["costs"]; X=ST["X"]
    D=np.abs(M-F); same=(D==0).mean(1)
    s_range=(D/R).mean(1); s_spread=np.minimum(D/(2*sd),3).mean(1)
    cm=np.array([c._par[0].cost_value for c in off]); cf=np.array([c._par[1].cost_value for c in off])
    rk=lambda x:np.searchsorted(costs,x)/max(len(costs)-1,1)
    crank=np.abs(rk(cm)-rk(cf)); best_rank=rk(np.fmin(cm,cf))
    step=np.minimum((np.abs(O-M)/sd).mean(1),(np.abs(O-F)/sd).mean(1))       # distance of the offspring to its nearest parent, in spreads
    nn=np.array([np.min((np.abs(X-o)/sd).mean(1)) for o in O])                # distance to the nearest member of the population
    q=lambda v:(np.argsort(np.argsort(v+1e-12*np.random.RandomState(0).rand(len(v))*(np.abs(v).max()+1e-300)))+.5)/len(v)
    dec=np.clip(1+np.log10(np.maximum(sd/np.maximum(ST["sd0"],1e-300),1e-30))/8,0,1).mean()
    lin=np.clip(ST["sd"]/ST["sd0"],0,1).mean(); rng=(costs[-1]-costs[0])/ST["rng0"]
    popf=[lin,dec,rng,min(p.generations_without_improvement,1e6)]
    rs=[]; QS=np.array([q(z) for z in (s_range,s_spread,crank,np.abs(cm-cf),best_rank,step,nn)]).T
    for i,c in enumerate(off):
        rs.append((c,flip[i],[np.fmin(cm[i],cf[i]),s_range[i],s_spread[i],same[i],abs(cm[i]-cf[i]),crank[i],best_rank[i],step[i],nn[i]]+list(QS[i])))
    ST["pend"]={"rows":rs,"costs":costs,"pop":popf+[len(off)]}
    mu._mutate_population([c for c,f in zip(off,flip) if f])
COLS="t mut win best surv s_range s_spread same dcost crank brank step nn q_range q_spread q_crank q_dcost q_brank q_step q_nn lin dec rng stag noff".split()
def task(a):
    b,fn,r=a; g,o=base(b); ROWS.clear(); ST.clear(); ST.update(B=40000,p=.05,R=random.Random(r))
    BaseCrossover._mate_pair=mate_pair; GAExecutor.find_costs=find_costs; GAExecutor.mutate=mutate
    gap,_,_=run(o,g,fn,r,911)
    return b,fn,r,gap,np.array(ROWS,dtype=float)
if __name__=="__main__":
    t=time.time(); bs=[x for x in STUD if x not in()]+["default_sep","default_non"]
    T=[(b,fn,r) for b in bs for fn in G[(STUD.get(b) or (b[8:],))[0]][1] for r in range(2)]
    if len(sys.argv)>1: T=T[::int(sys.argv[1])]
    with Pool(14) as p: out=p.map(task,T,chunksize=1)
    np.savez_compressed("uplift.npz",meta=np.array([(b,f,str(r),"%g"%g) for b,f,r,g,_ in out]),**{f"a{i}":x[4] for i,x in enumerate(out)})
    print(len(T),"runs",time.time()-t,"s")
