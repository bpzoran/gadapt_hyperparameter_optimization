"""Prototype: the type of the variable mutation is chosen by its history of success (adaptive operator selection, probability matching).
Config "<pool>:<rule>". Pools: A = cost_diversity, random; B = cost_diversity, variable_columnar_diversity, random, adaptive_step.
Rules: lib (the library: uniform, per value), uni (uniform, per offspring), and learned, per offspring:
  sr = success rate; imp = mean normalised improvement; rank = mean rank reward of the improvements in the window;
  mix(p1,p2,..) = fixed shares (the matched control). "alone:<token>" = one type only.
improvement = max(0, cost of the better parent - cost) / cost range of the survivors. Window: the last 50 K offspring, minimum share 0.2 / K."""
import sys,os; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),"new"))
from bases import *; import time; from collections import deque; from multiprocessing import Pool
from gadapt.execution.ga_executor import GAExecutor
from gadapt.operations.mutation.candidate_solution_mutation.base_decision_variable_mutation_selector import BaseDecisionVariableMutationSelector as Sel
from gadapt.operations.mutation.decision_variable_mutation.composed_decision_variable_mutator import ComposedDecisionVariableMutator as Comp
POOL={"A":["random","cost_diversity"],"B":["random","variable_columnar_diversity","cost_diversity","adaptive_step"]}   # the order in which the factory appends them
CLS={"RandomDecisionVariableMutator":"random","NormalDistributionVariableColumnarDiversityDecisionVariableMutator":"variable_columnar_diversity","NormalDistributionCostDiversityDecisionVariableMutator":"cost_diversity","AdaptiveStepDecisionVariableMutator":"adaptive_step"}
_mk,_sm,_fc=Comp._make_mutated_value,Sel.mutate,GAExecutor.find_costs
ST={}
def probs():
    K=ST["K"]; rule=ST["rule"]
    if rule=="uni": return np.full(K,1/K)
    if rule.startswith("mix"): return ST["mix"]
    if ST["dirty"]:
        ST["dirty"]=False; w=ST["win"]; ty=np.array([a for a,_ in w],int); im=np.array([b for _,b in w])
        if rule=="sr": r=(im>0).astype(float)
        elif rule=="imp": r=im
        else: r=np.where(im>0,(np.argsort(np.argsort(im))+1.)/max(len(im),1),0.)
        q=np.array([r[ty==k].mean() if (ty==k).any() else np.nan for k in range(K)])
        q=np.where(np.isnan(q),np.nanmax(q) if len(w) else 1.,q); s=q.sum()                                   # not tried lately: as good as the best
        m=.2/K; ST["p"]=np.full(K,1/K) if not s>0 or not np.isfinite(s) else m+(1-K*m)*q/s
    return ST["p"]
def smut(self,c,n):
    p=probs(); u,k=random.random(),0; a=p[0]
    while u>a and k<ST["K"]-1: k+=1; a+=p[k]
    ST["cur"]=POOL[ST["pool"]][k]; c._ty=k; return _sm(self,c,n)
def make(self):
    if "by" not in ST: ST["by"]={CLS[type(m).__name__]:m for m in self.mutators}; assert set(ST["by"])==set(POOL[ST["pool"]])
    m=ST["by"][ST["cur"]]; m.variable_value=self.variable_value; return m._make_mutated_value()
def find_costs(self):
    new=[c for c in self.population if math.isnan(c.cost_value) and getattr(c,"_ty",None) is not None]; _fc(self)
    R=ST.get("range",0.); t=min(3,int(4*self.population.number_of_evaluations/ST["B"]))
    for c in new:
        if math.isnan(c.cost_value): continue
        d=max(0.,c.parent_cost_value-c.cost_value); ST["win"].append((c._ty,min(d/R,1.) if R>0 else float(d>0))); ST["n"][t,c._ty]+=1; ST["dirty"]=True
    k=[c.cost_value for c in self.population if not math.isnan(c.cost_value)]; ST["range"]=max(k)-min(k)
def task(a):
    b,cfg,fn,r,offset=a; g,o=base(b); pool,_,rule=cfg.partition(":"); ST.clear(); Comp._make_mutated_value,Sel.mutate,GAExecutor.find_costs=_mk,_sm,_fc
    if pool=="alone": o["decision_variable_mutation"]=rule
    elif pool!="tuned":
        o["decision_variable_mutation"]=", ".join(POOL[pool]); K=len(POOL[pool])
        if rule!="lib":
            ST.update(K=K,pool=pool,rule=rule,win=deque(maxlen=50*K),n=np.zeros((4,K)),dirty=True,p=None,B=40000)
            if rule.startswith("mix"): ST["mix"]=np.array([float(x) for x in rule[rule.index("(")+1:-1].split(",")])
            Comp._make_mutated_value,Sel.mutate,GAExecutor.find_costs=make,smut,find_costs
    gap,h,ar=run(o,g,fn,r,offset); return b,cfg,fn,r,gap,h[-8],ar,ST["n"].tolist() if "n" in ST else 0
def go(bs,cfgs,seeds,offset,out):
    t=time.time(); T=[(b,c,fn,r,offset) for b in bs for fn in G[base(b)[0]][1] for r in range(seeds) for c in cfgs]
    with Pool(14) as p: res=p.map(task,T,chunksize=2)
    json.dump(res,open(out,"w")); print(out,len(T),"runs %.0f s"%(time.time()-t),flush=True)
def show(files,refs,shares=True):
    from scipy.stats import wilcoxon
    A={};N={}
    for f in files:
        for b,c,fn,r,gap,h,ar,n in json.load(open(f)):
            c=c.split("(")[0]; A.setdefault(c,{})[(b,fn,r)]=math.log10(max(ar,1e-300))
            if n: N.setdefault(c,[]).append(np.array(n))
    rng=np.random.default_rng(0)
    for ref in refs:
        bs=sorted({k[0] for k in A[ref]}); print(f"\nreference {ref:24s} diff [95 % interval]      median better       p   "+" ".join(f"{b[:12]:>12s}" for b in bs))
        for c,v in A.items():
            ks=[k for k in v if k in A[ref]]
            if c==ref or not ks: continue
            D={b:np.array([v[k]-A[ref][k] for k in ks if k[0]==b]) for b in bs}; D={b:x for b,x in D.items() if len(x)}; d=np.concatenate(list(D.values()))
            bt=np.percentile([np.mean([rng.choice(x,len(x)).mean() for x in D.values()]) for _ in range(1000)],[2.5,97.5]); p=wilcoxon(d).pvalue if np.any(abs(d)>1e-12) else 1
            print(f"  {c:32s} {np.mean([x.mean() for x in D.values()]):+.2f} [{bt[0]:+.2f}, {bt[1]:+.2f}] {np.median(d):+8.3f} {np.mean(d<-1e-9):5.0%} {p:9.1g}  "+" ".join(f"{D[b].mean():+12.2f}" if b in D else " "*12 for b in bs))
    if shares:
        for c,L in N.items():
            m=sum(x/max(x.sum(),1) for x in L); m=np.array([x/max(x.sum(),1e-9) for x in m]); print(f"  shares {c:10s} (per quarter of the budget) ",POOL[c[0]],[[round(float(y),2) for y in x] for x in m])
if __name__=="__main__":
    BS=["default_sep","default_non","divall_sep","divall_non","sep303"]
    R=["lib","uni","sr","imp","rank"]
    if sys.argv[1]=="scr": go(BS,["A:"+x for x in R]+["alone:cost_diversity"],2,8000,"aos_A.json"); go(BS,["B:"+x for x in R]+["alone:adaptive_step","tuned"],2,8000,"aos_B.json"); show(["aos_A.json","aos_B.json"],["A:lib","B:lib","tuned"])
