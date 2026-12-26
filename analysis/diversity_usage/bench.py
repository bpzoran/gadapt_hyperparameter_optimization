"""End-to-end paired runs with a replaced decision: how many offspring are mutated (rate) and which ones (selection).
number mutated = round(share * rate(t) * offspring); everything else of the base configuration is unchanged."""
import time; from collections import deque; from multiprocessing import Pool; from bases import *
from gadapt.execution.ga_executor import GAExecutor
from gadapt.operations.crossover.base_crossover import BaseCrossover
from gadapt.operations.mutation.learned_coordinates import LearnedCoordinates
_mp,_fc,_mu=BaseCrossover._mate_pair,GAExecutor.find_costs,GAExecutor.mutate
ST={}
NEED_X={"pspread","dec4","dec8","dec12","look20","lin"}
def V(cs): return np.array([[g.value for g in c] for c in cs],float)
def mate_pair(self,m,f,pop):
    a,b=_mp(self,m,f,pop); a._par=b._par=(m,f); return a,b
def find_costs(self):
    _fc(self); p=self.population; k=[c for c in p if not math.isnan(c.cost_value)]
    c=[x.cost_value for x in k]; ST["cmin"],ST["cmax"]=min(c),max(c); ST["costs"]=np.sort(c)
    if "lg0" not in ST: ST["lg0"]=math.log(ST["cmax"]-ST["cmin"]+1) or 1; ST["range0"]=max(ST["cmax"]-ST["cmin"],1e-300)
    if ST["rate"] in NEED_X or ST["sel"].startswith(("spread","step")):
        sd=V(k).std(0); ST["sd"]=sd; ST.setdefault("sd0",np.maximum(sd,1e-300)); ST.setdefault("h",deque(maxlen=20)).append(np.maximum(sd,1e-300))
def rate(p):
    r=ST["rate"]
    if r=="1": return 1.
    if r=="0": return 0.
    if r=="cost": return 1-min(1,math.log(ST["cmax"]-ST["cmin"]+1)/ST["lg0"])                    # the library's cost diversity
    if r.startswith("cdec"): return min(1,max(0,-math.log10(max((ST["cmax"]-ST["cmin"])/ST["range0"],1e-300))/float(r[4:])))  # decades of cost range
    if r=="lin": return 1-float(np.clip(ST["sd"]/ST["sd0"],0,1).mean())                             # columnar, linear
    if r.startswith("dec"): return float(np.clip(-np.log10(np.maximum(ST["sd"]/ST["sd0"],1e-300))/float(r[3:]),0,1).mean())   # decades of spread
    if r=="look20": return 1-float(np.clip(ST["sd"]/np.max(ST["h"],0),0,1).mean())
    if r=="stag": s=p.generations_without_improvement; return s/(s+10.)
    if r=="time": return p.number_of_evaluations/ST["B"]
    if r=="inv": return min(1,math.log(ST["cmax"]-ST["cmin"]+1)/ST["lg0"])
    raise ValueError(r)
def key(sel,off):
    if sel=="random": return np.random.rand(len(off))
    pr=[c._par for c in off]; cm=np.array([a.cost_value for a,_ in pr]); cf=np.array([b.cost_value for _,b in pr])
    if sel=="cost": return np.abs(cm-cf)
    if sel=="costhi": return -np.abs(cm-cf)
    if sel=="good": return np.fmin(cm,cf)
    if sel=="bad": return -np.fmin(cm,cf)
    M,F=V([a for a,_ in pr]),V([b for _,b in pr])
    if sel in("struct","structhi"):
        R=ST.setdefault("R",np.array([g.decision_variable.max_value-g.decision_variable.min_value for g in off[0]])); v=(np.abs(M-F)/R).mean(1); return v if sel=="struct" else -v
    sd=np.maximum(ST["sd"],1e-300)
    if sel=="spread": return np.minimum(np.abs(M-F)/(2*sd),1).mean(1)
    O=V(off); return np.minimum((np.abs(O-M)/sd).mean(1),(np.abs(O-F)/sd).mean(1))                  # "step"
def pprob(off):
    r=ST["rate"]; pr=[c._par for c in off]
    if r.startswith("pcdec"):                                                         # decades of the parents' cost difference
        d=np.array([abs(a.cost_value-b.cost_value) for a,b in pr]); return np.clip(-np.log10(np.maximum(d/ST["range0"],1e-300))/float(r[5:]),0,1)
    M,F=V([a for a,_ in pr]),V([b for _,b in pr])
    if r=="pspread": return 1-np.minimum(np.abs(M-F)/(2*np.maximum(ST["sd"],1e-300)),1).mean(1)      # parents' distance / current spread
    R=ST.setdefault("R",np.array([g.decision_variable.max_value-g.decision_variable.min_value for g in off[0]]))
    return np.clip(-np.log10(np.maximum((np.abs(M-F)/R).mean(1),1e-300))/float(r[4:]),0,1)              # pdecN: decades of the parents' distance
def mutate(self):
    p=self.population
    off=[c for c in p if math.isnan(c.cost_value) and not c.is_immigrant and c.population_generation==p.population_generation]
    if not off: return
    if ST["rate"].startswith("p"):                                                   # a probability per offspring, from its parents
        ch=[c for c,q in zip(off,ST["share"]*pprob(off)) if random.random()<q]
        mu=self.population_mutator; mu.population=p; mu._mutate_population(ch)
        ST["nm"]=ST.get("nm",0)+len(ch); ST["no"]=ST.get("no",0)+len(off)
        for c in p: c._par=None
        return
    x=ST["share"]*rate(p)*len(off); n=int(x)+(random.random()<x-int(x))
    mu=self.population_mutator; mu.population=p
    if n:
        s=ST["sel"]; td=s.endswith("!"); s=s.rstrip("!")
        if s=="both": s=random.choice(("struct","cost"))
        if n>=len(off): ch=off
        elif s=="random": ch=random.sample(off,n)
        else:
            k=key(s,off)+0.; rk=np.lexsort((np.random.rand(len(off)),k))                         # lowest first, random ties
            if td: ch=[off[i] for i in rk[:n]]
            else:                                                                               # the library's roulette wheel by rank
                w=np.arange(len(off),0,-1.); ch=[off[i] for i in np.random.choice(rk,n,replace=False,p=w/w.sum())]
        mu._mutate_population(ch)
    ST["nm"]=ST.get("nm",0)+n; ST["no"]=ST.get("no",0)+len(off)
    for c in p: c._par=None
def task(a):
    b,cfg,fn,r,offset=a; g,o=base(b); ST.clear()
    if cfg=="lib": BaseCrossover._mate_pair,GAExecutor.find_costs,GAExecutor.mutate=_mp,_fc,_mu
    else:
        rt,sel,sh=cfg.split("|"); ST.update(rate=rt,sel=sel,share=float(sh),B=40000)
        BaseCrossover._mate_pair,GAExecutor.find_costs,GAExecutor.mutate=mate_pair,find_costs,mutate
        o={**o,"population_mutation_selection":"random"}
    gap,h,ar=run(o,g,fn,r,offset)
    return b,cfg,fn,r,gap,h[-8],ar,ST.get("nm",0)/max(ST.get("no",1),1)
def go(bs,cfgs,seeds,offset,out,workers=14):
    t=time.time(); T=[(b,c,fn,r,offset) for b in bs for fn in G[base(b)[0]][1] for r in range(seeds) for c in cfgs]
    with Pool(workers) as p: res=p.map(task,T,chunksize=2)
    json.dump(res,open(out,"w")); print(out,len(T),"runs %.0f s"%(time.time()-t)); return res
def table(res,ref):
    from scipy.stats import wilcoxon
    A={}
    for b,c,fn,r,gap,h,ar,sh in res: A.setdefault(b,{}).setdefault(c,{})[(fn,r)]=(math.log10(max(ar,1e-300)),h is not None,sh)
    for b,C in A.items():
        print(f"\n{b}"); R=C.get(ref)
        for c,v in C.items():
            ks=sorted(v); s=np.mean([v[k][0] for k in ks]); d=np.array([v[k][0]-R[k][0] for k in ks])
            p=wilcoxon(d).pvalue if np.any(np.abs(d)>1e-12) else 1
            print(f"  {c:22s} score {s:7.3f} diff {d.mean():+7.3f} med {np.median(d):+7.3f} better {np.mean(d<-1e-9):4.0%} p {p:7.1g} solved {np.mean([v[k][1] for k in ks]):4.0%} mutated {np.mean([v[k][2] for k in ks]):4.0%}")
