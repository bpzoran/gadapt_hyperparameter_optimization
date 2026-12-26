"""Base configurations and one-run helper (gadapt 0.6.10 = the library repository)."""
import sys, os, json, random, math
HPO=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0]=[os.path.join(HPO,"vendor","gadapt-0.6.10"),HPO]
os.environ.setdefault("OMP_NUM_THREADS","1")
import numpy as np
from gadapt_hpo.benchmarks.registry import get_problem
from gadapt_hpo.evaluation import TargetRecorder, area_gap, GADAPT_TIMEOUT_SECONDS
from gadapt_hpo.search_space import complete, gadapt_options
SEP=["sphere","rastrigin","styblinski_tang","high_conditioned_elliptic","levy"]
NON=["rosenbrock","ackley","griewank","schwefel_1_2","expanded_schaffer_f6"]
def load(name):
    d=json.load(open(os.path.join(HPO,"results",f"gadapt-{name}_validation.json"))); c=d["candidates"]
    b=min(c,key=lambda k:c[k].get('score',c[k].get('evaluation',{}).get('score',9)))
    return gadapt_options(complete(c[b]["config"]))
G={"sep":("shifted",SEP),"non":("shifted",NON),"rot":("shifted_rotated",SEP+NON)}
STUD={"pmrcost_sep":("sep","div-only-pmr-cost-separable-20d-2000-shifted-area"),
"pmrcost_non":("non","div-only-pmr-cost-nonseparable-20d-2000-shifted-area"),
"pmrcost_rot":("rot","div-only-pmr-cost-all-20d-2000-shifted-rotated-area"),
"divall_sep":("sep","div-all-separable-20d-2000-shifted-area"),
"divall_non":("non","div-all-nonseparable-20d-2000-shifted-area"),
"divall_rot":("rot","div-all-all-20d-2000-shifted-rotated-area"),
"parent_as_rot":("rot","div-only-parent-selection-as-all-20d-2000-shifted-rotated-area"),
"dvcost_rot":("rot","div-only-dv-cost-all-20d-2000-shifted-rotated-area"),
"pmrcol_as_non":("non","div-only-pmr-columnar-as-nonseparable-20d-2000-shifted-area"),
"best_rot":("rot","0610-all-20d-2000-shifted-rotated-area")}
DEFAULT={}
def base(name):
    if name.startswith("default_"): return name[8:],dict(DEFAULT)
    g,s=STUD[name]; return g,load(s)
def run(opts,group,fn,r,offset,n=20,budget=40000,step=None):
    from gadapt.ga import GA
    tr,_=G[group]; pr=get_problem(f"{fn}-{n}")
    rec=TargetRecorder(pr.cost_function(tr,r%4),pr.optimum)
    seed=(offset*100003+(SEP+NON).index(fn)*1009+r)%(2**31-1)
    random.seed(seed); np.random.seed(seed)
    ga=GA(cost_function=rec,exit_check="evaluations",max_evaluations=budget,timeout=GADAPT_TIMEOUT_SECONDS,**opts)
    for lo,hi in pr.bounds: ga.add(min_value=lo,max_value=hi,step=step)
    res=ga.execute()
    if not res.success: raise RuntimeError(str(res.message))
    gap=float(res.min_cost)-pr.optimum
    hits={L:next((c for c,lv in rec.curve if lv<=L+1e-12),None) for L in range(2,-9,-1)}
    return gap,hits,area_gap(gap,rec.curve,budget)
