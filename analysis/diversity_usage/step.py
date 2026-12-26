"""Diversity as the mutation STEP: std of variable j = c * |mother_j - father_j| (pstep) or c * current population spread_j (sstep).
Fallbacks: parents equal in j -> the population spread; that is 0 too -> the library's lower bound. All variants: share 50 % of the offspring, mixed with 'random'."""
from bench import *
import bench
from gadapt.operations.mutation.candidate_solution_mutation.base_decision_variable_mutation_selector import BaseDecisionVariableMutationSelector as Sel
from gadapt.operations.mutation.decision_variable_mutation.normal_distribution_cost_diversity_decision_variable_mutator import NormalDistributionCostDiversityDecisionVariableMutator as N
_sm,_std=Sel.mutate,N._calculate_normal_distribution_standard_deviation
def smut(self,c,n):
    par=getattr(c,"_par",None); ST["pv"]={g.decision_variable.variable_id:(i,abs(a.value-b.value)) for i,(g,a,b) in enumerate(zip(c,*par))} if par else {}
    return _sm(self,c,n)
def std(self):
    dv=self.variable_value.decision_variable; R=dv.max_value-dv.min_value; i,d=ST["pv"].get(dv.variable_id,(None,0.)); s=ST["sd"][i] if i is not None else 0.
    v=d if (ST["mode"]=="pstep" and d>0) else s
    if ST["var"]=="m" and random.random()<.5: return _std(self)                      # half the mutations use the library's cost-diversity step
    x=min(ST["c"]*v/R,1.) if v>0 else self._get_lower_bound_of_std_dev()
    return max(x,self._get_lower_bound_of_std_dev()) if ST["var"]=="f" else x        # f: never below the library's lower bound
def stask(a):
    b,cfg,fn,r,offset=a; dv,sh=cfg.split("@"); g,o=base(b); mode,_,c=dv.partition(":"); var=c[:1] if c[:1] in("m","f") else ""; c=c[len(var):]; ex=c.endswith("x"); c=c.rstrip("x")  # x: without 'random'
    Sel.mutate,N._calculate_normal_distribution_standard_deviation=_sm,_std; ST.clear()
    ST.update(rate="1",sel="spread",share=float(sh),B=40000,mode=mode,var=var,c=float(c or 1))                # sel "spread" only makes find_costs keep the spreads
    BaseCrossover._mate_pair,GAExecutor.find_costs,GAExecutor.mutate=mate_pair,find_costs,mut2
    if mode in("pstep","sstep"): Sel.mutate,N._calculate_normal_distribution_standard_deviation=smut,std; tok="cost_diversity"
    else: tok=mode
    if mode!="tuned": o["decision_variable_mutation"]=tok if ex or tok=="adaptive_step" else tok+", random"
    o["population_mutation_selection"]="random"
    gap,h,ar=run(o,g,fn,r,offset); return b,cfg,fn,r,gap,h[-8],ar,ST["nm"]/ST["no"]
def mut2(self):
    ST["sel"]="random"
    try: mutate(self)
    finally: ST["sel"]="spread"
def sgo(bs,cfgs,seeds,offset,out):
    t=time.time(); T=[(b,c,fn,r,offset) for b in bs for fn in G[base(b)[0]][1] for r in range(seeds) for c in cfgs]
    with Pool(14) as p: res=p.map(stask,T,chunksize=2)
    json.dump(res,open(out,"w")); print(out,len(T),"runs %.0f s"%(time.time()-t),flush=True)
if __name__=="__main__":
    from screen import pooled
    sgo(["default_sep","default_non","divall_sep","divall_non"],[f"{m}:{v}@0.5" for m in("pstep","sstep") for v in("3","f1","m1")],2,4000,"step2.json"); pooled(["step1.json","step2.json"],"cost_diversity@0.5")
