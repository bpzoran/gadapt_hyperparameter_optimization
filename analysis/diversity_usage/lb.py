"""Prototype: diversities relative to K generations ago instead of the first population (cost and columnar). Patches of the library, one rule at a time.
Arm = <rule><K>; K = 0: relative to the first population. lb.py's columnar measure is the library's one (stdev of log(value - min + 1)).
 Success target of adaptive_step (the only mutator), between 0.05 (converged) and 0.2:
  T = by cost diversity (the library's options)   Q = by columnar diversity, one target per variable   P = Q, the coefficients shuffled between the variables
  I = T inverted (0.2 while the costs converge, 0.05 when their diversity is steady)     con<x> = constant target x %, no diversity     v1 = plain adaptive_step (20 %)
 Rules of the configuration as it is (cost and columnar ones together):
  W = width of the Gaussian step   S = selection of the variables   R = number of mutated candidate solutions   N = number of mutated variables   X = crossover probability   A = all five
  base = nothing changed.   Prefix "c": with adaptive_step and a constant target of 5 % instead of the configuration's mutators (cS50 etc.; compare with con5)"""
import sys,os; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),"new"))
from bases import *; import time,re; from collections import deque; from multiprocessing import Pool
from gadapt.execution.ga_executor import GAExecutor
from gadapt.utils import ga_utils
import gadapt.factory.ga_factory as F
from gadapt.operations.mutation.decision_variable_mutation.adaptive_step_decision_variable_mutator import AdaptiveStepDecisionVariableMutator as AS
from gadapt.operations.population_update.cost_diversity_population_updater import CostDiversityPopulationUpdater as CU
from gadapt.operations.decision_variable_update.variable_columnar_diversity_decision_variable_updater import ColumnarDiversityDecisionVariableUpdater as VU
WC,WV=F.NormalDistributionCostDiversityDecisionVariableMutator,F.NormalDistributionVariableColumnarDiversityDecisionVariableMutator
SEL=F.VariableColumnarDiversityDecisionVariableMutationSelector; NR=F.VariableColumnarDiversityDecisionVariableMutationRateDeterminator
RC,RV=F.CostDiversityCandidateSolutionMutationRateDeterminator,F.VariableColumnarDiversityCandidateSolutionMutationRateDeterminator
XC,XV=F.CostDiversityCrossoverProbabilityDeterminator,F.ColumnarDiversityCrossoverProbabilityDeterminator
ORG={(k,n):getattr(k,n) for k,n in [(AS,"target_success_rate"),(AS,"learn"),(CU,"__init__"),(CU,"_update_population"),(VU,"_update_decision_variables"),(WC,"_calculate_normal_distribution_standard_deviation"),
 (WV,"_calculate_normal_distribution_standard_deviation"),(SEL,"_mutate_candidate_solution"),(NR,"_get_number_of_mutation_decision_variables"),(RC,"_get_mutation_rate"),
 (RV,"_get_number_of_mutation_candidate_solutions"),(XC,"get_crossover_probability"),(XV,"get_crossover_probability"),(GAExecutor,"execute")]}
ST={}; EXACT=bool(os.environ.get('LB_EXACT')); import statistics as stat
def reset(): [setattr(k,n,f) for (k,n),f in ORG.items()]
def upd(self):
    ORG[(VU,"_update_decision_variables")](self); P=[c for c in self.population if not c.is_immigrant]; g=self.population.population_generation
    dv=[x.decision_variable for x in P[0]]; ids=[d.variable_id for d in dv]
    V=np.array([[x.value for x in c] for c in P]); s=np.std(np.log(V-np.array([d.min_value for d in dv])+1.),axis=0,ddof=1); s[np.ptp(V,axis=0)==0]=0.
    if EXACT: s=np.array([0. if len(set(c))<=1 else stat.stdev([math.log((v-d.min_value)+1.) for v in c]) for c,d in zip(V.T.tolist(),dv)])
    H=ST["H"]
    if H and H[-1][0]==g: H.pop()
    H.append((g,s))
    while len(H)>ST["K"]+1: H.popleft()
    r=H[0][1]; rec=np.where(s==0,0.,np.where(r==0,1.,np.clip(s/np.where(r==0,1.,r),0.,1.)))
    ST["rec"]=dict(zip(ids,rec.tolist())); ST["fst"]={d.variable_id:d.columnar_diversity_coefficient for d in dv}; ST["dv"]=dv
def setc(which):
    m=ST[which]
    for d in ST["dv"]: d.columnar_diversity_coefficient=m[d.variable_id]
def col(k,n):                                                    # the rule reads the recent columnar coefficients
    f=ORG[(k,n)]
    def w(self,*a):
        setc("rec")
        try: return f(self,*a)
        finally: setc("fst")
    setattr(k,n,w)
def cost(k,n):                                                   # the rule reads the recent cost coefficient
    f=ORG[(k,n)]
    def w(self,*a):
        p=ST["pop"].population; o=p.relative_cost_diversity_coefficient; p.relative_cost_diversity_coefficient=p.recent_relative_cost_diversity_coefficient
        try: return f(self,*a)
        finally: p.relative_cost_diversity_coefficient=o
    setattr(k,n,w)
def wv(self):
    d=self.variable_value.decision_variable; o=d.columnar_diversity_coefficient; d.columnar_diversity_coefficient=ST["rec" if "W" in ST["R"] else "fst"][d.variable_id]
    try: return ORG[(WV,"_calculate_normal_distribution_standard_deviation")](self)
    finally: d.columnar_diversity_coefficient=o
def ex(self): ST["pop"]=self; return ORG[(GAExecutor,"execute")](self)
def note(t): ST["t"][min(3,int(4*ST["pop"].population.number_of_evaluations/ST["B"]))]+=(t,1); return t
LO,HI=.05,.2
def tgt(self):
    t=ORG[(AS,"target_success_rate")](self)
    if ST["rule"]=="I": t=LO+HI-t
    elif ST["rule"]=="con": t=ST["con"]
    return note(t)
def learnq(self,c):                                              # the library's learn with one target per variable
    if math.isnan(c.parent_cost_value) or math.isnan(c.cost_value): return
    ok=c.cost_value<c.parent_cost_value; m=ST["fst" if ST["K"]==10**9 else "rec"]
    if ST["rule"]=="P": ks=list(m); v=list(m.values()); ST["rng"].shuffle(v); m=dict(zip(ks,v))
    for x in c:
        if not x.adaptive_step: continue
        d=x.decision_variable; t=note(LO+(HI-LO)*m[d.variable_id]); f=self.SUCCESS_FACTOR if ok else math.exp(-self.SUCCESS_LOG_FACTOR*t/(1-t))
        self._step_widths[d.variable_id]=min(max(self.step_width(d)*f,self.ABSOLUTE_MIN_STEP_WIDTH),self.max_step_width)
def setup(o,arm,B,seed):
    """Patches for one run; changes the options o"""
    reset(); ST.clear(); ST.update(B=B,t=np.zeros((4,2)),rng=np.random.default_rng(seed),H=deque(),R="",rule="",K=0); GAExecutor.execute=ex
    if arm=="base": return
    c=arm[0]=="c" and arm[1].isupper(); a=arm[1:] if c else arm
    if c or a[:3]=="con" or a[0] in "TQPIv":
        o["decision_variable_mutation"]="adaptive_step"
        if a!="v1": o["adaptive_step_min_success_rate"]=LO
        AS.target_success_rate=tgt
        if c or a[:3]=="con": ST.update(rule="con",con=.05 if c else float(a[3:])/100)
    if a=="v1" or a[:3]=="con": return
    r,K=re.fullmatch(r"([A-Z]+)(\d+)",a).groups(); K=int(K) or 10**9; ST["K"]=K
    if r in("T","I"):
        ST["rule"]=r
        if K<10**9: o["adaptive_step_diversity_lookback"]=K
        return
    VU._update_decision_variables=upd
    if r in "QP": ST["rule"]=r; AS.learn=learnq; return
    ST["R"]=R="WSRNX" if r=="A" else r
    def ini(self,lookback=None): ORG[(CU,"__init__")](self,lookback=K)
    CU.__init__=ini
    if "W" in R: cost(WC,"_calculate_normal_distribution_standard_deviation")
    if "W" in R or "S" in R: WV._calculate_normal_distribution_standard_deviation=wv
    if "S" in R: col(SEL,"_mutate_candidate_solution")
    if "R" in R: cost(RC,"_get_mutation_rate"); col(RV,"_get_number_of_mutation_candidate_solutions")
    if "N" in R: col(NR,"_get_number_of_mutation_decision_variables")
    if "X" in R: cost(XC,"get_crossover_probability"); col(XV,"get_crossover_probability")
def task(a):
    b,arm,fn,r,off,n=a; g,o=base(b); B=2000*n; setup(o,arm,B,r)
    gap,h,ar=run(o,g,fn,r,off,n=n,budget=B); t=ST["t"]
    return b,arm,fn,r,gap,h[-8],ar,n,(t[:,0]/np.maximum(t[:,1],1)).round(4).tolist(),ST["pop"].population.population_generation
def go(bs,arms,seeds,off,n,out,w=14):
    t=time.time(); T=[(b,a,fn,r,off,n) for r in range(seeds) for b in bs for fn in G[base(b)[0]][1] for a in arms]; res=[]
    with Pool(w) as p:
        for x in p.imap(task,T,chunksize=1):
            res.append(x)
            if len(res)%60==0: print(out,len(res),"of",len(T),"%.0f s"%(time.time()-t),flush=True)
    json.dump(res,open(out,"w")); print(out,len(T),"runs done %.0f s"%(time.time()-t),flush=True)
