"""Prototype: step width of variable j = m * spread_j, m learned with the success rule of adaptive_step (+0.2 / -0.05 in the log), spread_j = standard
deviation of the survivors / range of the variable. A patch of the adaptive_step mutator; everything else (random draws, reflection) stays the same.
Rules: <scope><scale>[b].  scope v = one factor per variable, g = one factor for all variables.
  scale 1 = no spread (v1 = adaptive_step itself, g1 = one learned width for all), s = spread_j, m = mean spread of all variables, p = the spreads shuffled between the variables
  n<x> = no spread, the width is multiplied by 10^(x * normal random number) for every mutated value (the control without diversity)
  b = the factor stays within 0.05 to 3, so the spread must supply the scale.
Spread 0: the last positive one is kept. All start at the width 0.6 of adaptive_step (factor 2 x the spread of a uniform population). Other names: lib:<decision_variable_mutation>, tuned."""
import sys,os; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),"new"))
from bases import *; import time; from multiprocessing import Pool
from gadapt.execution.ga_executor import GAExecutor
from gadapt.operations.mutation.decision_variable_mutation.adaptive_step_decision_variable_mutator import AdaptiveStepDecisionVariableMutator as AS
_sw,_le,_st,_fc=AS.step_width,AS.learn,AS.start_run,GAExecutor.find_costs
ST={}; U=1/math.sqrt(12)
NOS="1n"                                                                         # the rules without a spread
def scale(j): return ST["s"].get(j,U) if ST["sc"] not in NOS else 1.
def fac(j): return ST["m"].get(j if ST["v"] else 0,ST["m0"])
def width(self,dv):
    j=dv.variable_id; e=10**random.gauss(0.,ST["sig"]) if ST["sc"]=="n" else 1.; return min(max(fac(j)*scale(j)*e,self.ABSOLUTE_MIN_STEP_WIDTH),self.max_step_width)
def start(self): ST["m"]={}; ST["s"]={}; ST["log"]={}; ST["m0"]=self.max_step_width/(U if ST["sc"] not in NOS else 1.)
def learn(self,c):
    if math.isnan(c.parent_cost_value) or math.isnan(c.cost_value): return
    ok=c.cost_value<c.parent_cost_value; f=self.SUCCESS_FACTOR if ok else self._failure_factor()
    ids=[x.decision_variable.variable_id for x in c if x.adaptive_step]
    if not ids: return
    ST["n"][min(3,int(4*ST["pop"].number_of_evaluations/40000))]+=(ok,1)
    if ST["v"]: up=[(j,scale(j)) for j in ids]
    else: up=[(0,float(np.mean([scale(j) for j in ids])))]
    for k,s in up:
        m=ST["m"].get(k,ST["m0"])*f; m=min(max(m,self.ABSOLUTE_MIN_STEP_WIDTH/s),self.max_step_width/s)
        ST["m"][k]=min(max(m,.05),3.) if ST["b"] else m
def find_costs(self):
    ST["pop"]=self.population; _fc(self); L=[[x.value for x in c] for c in self.population if not math.isnan(c.cost_value)]
    dv=[x.decision_variable for x in self.population[0]] if hasattr(self.population,"__getitem__") else [x.decision_variable for x in next(iter(self.population))]
    s=np.std(np.array(L),axis=0)/np.array([v.max_value-v.min_value for v in dv]); ids=[v.variable_id for v in dv]
    if "sd" in ST: ST["sd"].append(np.std(np.log10(np.maximum(s,1e-18))))
    if ST["sc"] not in NOS:
        if ST["sc"]=="m": s=np.full(len(s),s.mean())
        elif ST["sc"]=="p": s=s[ST["rng"].permutation(len(s))]
        for j,x in zip(ids,s):
            if x>1e-300: ST["s"][j]=float(x)
    t=int(4*self.population.number_of_evaluations/40000)
    if t not in ST["log"]: ST["log"][t]=[float(np.mean([math.log10(fac(j)) for j in ids])),float(np.mean(np.log10(np.maximum(s,1e-18))))]
def task(a):
    b,cfg,fn,r,offset=a; g,o=base(b); ST.clear(); AS.step_width,AS.learn,AS.start_run,GAExecutor.find_costs=_sw,_le,_st,_fc
    if cfg.startswith("lib:"): o["decision_variable_mutation"]=cfg[4:]
    elif cfg!="tuned":
        o["decision_variable_mutation"]="adaptive_step"
        ST.update(v=cfg[0]=="v",sc=cfg[1],b=cfg.endswith("b"),sig=float(cfg[2:]) if cfg[1]=="n" else 0.,n=np.zeros((4,2)),rng=np.random.default_rng(r),m={},s={},log={},m0=1.)
        AS.step_width,AS.learn,AS.start_run,GAExecutor.find_costs=width,learn,start,find_costs
    gap,h,ar=run(o,g,fn,r,offset); return b,cfg,fn,r,gap,h[-8],ar,(dict(n=ST["n"].tolist(),log=ST["log"]) if "n" in ST else 0)
def go(bs,cfgs,seeds,offset,out,w=14):
    t=time.time(); T=[(b,c,fn,r,offset) for b in bs for fn in G[base(b)[0]][1] for r in range(seeds) for c in cfgs]; res=[]
    with Pool(w) as p:
        for x in p.imap(task,T,chunksize=1):
            res.append(x)
            if len(res)%100==0: print(out,len(res),"of",len(T),"%.0f s"%(time.time()-t),flush=True)
    json.dump(res,open(out,"w")); print(out,len(T),"runs %.0f s"%(time.time()-t),flush=True)
DEV=["default_sep","default_non","divall_sep","divall_non","sep303"]
RULES=["v1","vs","vp","vsb","g1","gs","gm","gp","gsb"]
if __name__=="__main__": go(DEV,RULES+["lib:cost_diversity, random","tuned"],2,14000,"spr_scr.json")
