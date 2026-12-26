"""old = rounded (HEAD); exact = not rounded; near = ranked by exact values, but |diversity| < 5e-9 still counts as the same parents."""
import sys,os; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),"new"))
from bases import *; import time; from multiprocessing import Pool
from gadapt.operations.candidate_solution_update.parent_diversity_candidate_solution_updater import ParentDiversityCandidateSolutionUpdater as P
from gadapt.operations.mutation.population_mutation.parent_diversity_candidate_solution_mutation_selector import ParentDiversityCandidateSolutionMutationSelector as Sl
from gadapt.utils import ga_utils
_s=Sl._get_candidate_solutions_for_mutation
class Near(float):
    def __eq__(self,o): return abs(float(self))<5e-9 if o==0 and not isinstance(o,Near) else float(self)==float(o)
    __hash__=float.__hash__
def t(a):
    b,c,fn,r=a; g,o=base(b)
    P._get_parent_structural_diversity={"old":lambda s:round(ga_utils.average(s._genetic_diversity),8),"exact":lambda s:ga_utils.average(s._genetic_diversity),"near":lambda s:Near(ga_utils.average(s._genetic_diversity)),"not forced":lambda s:round(ga_utils.average(s._genetic_diversity),8)}[c]
    if c=="not forced": o={**o,"must_mutate_for_same_parents":False}
    gap,h,ar=run(o,g,fn,r,6000); return b,c,fn,r,gap,h[-8],ar,0
if __name__=="__main__":
    s=time.time(); T=[(b,c,fn,r) for b in("default_sep","default_non","divall_sep") for fn in G[base(b)[0]][1] for r in range(8) for c in("old","exact","near","not forced")]
    with Pool(14) as p: res=p.map(t,T,chunksize=2)
    json.dump(res,open("round.json","w")); print(len(T),"runs %.0f s"%(time.time()-s))
