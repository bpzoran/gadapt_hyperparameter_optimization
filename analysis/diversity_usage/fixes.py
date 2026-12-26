"""The library's own rule, with its two defects fixed: (a) structural diversity not rounded, (b) the cost reference created for parent_diversity."""
from bench import *
from gadapt.factory.ga_factory import GAFactory
from gadapt.operations.candidate_solution_update.parent_diversity_candidate_solution_updater import ParentDiversityCandidateSolutionUpdater as P
from gadapt.operations.population_update.cost_diversity_population_updater import CostDiversityPopulationUpdater as C
from gadapt.utils import ga_utils
_r,_u=P._get_parent_structural_diversity,GAFactory._get_population_updater
def upd(self):
    return C(None) if "parent_diversity" in self._split_option(self._ga.population_mutation_selection) and type(_u(self)).__name__=="BasePopulationUpdater" else _u(self)
def ftask(a):
    b,cfg,fn,r,offset=a; g,o=base(b)
    P._get_parent_structural_diversity=(lambda self: ga_utils.average(self._genetic_diversity)) if cfg=="fixed" else _r
    GAFactory._get_population_updater=upd if cfg=="fixed" else _u
    if cfg=="pms random": o={**o,"population_mutation_selection":"random"}
    gap,h,ar=run(o,g,fn,r,offset); return b,cfg,fn,r,gap,h[-8],ar,0
if __name__=="__main__":
    t=time.time(); T=[(b,c,fn,r,2000) for b in ["divall_sep","divall_non","parent_as_rot"] for fn in G[base(b)[0]][1] for r in range(3) for c in("lib","fixed","pms random")]
    with Pool(14) as p: res=p.map(ftask,T,chunksize=2)
    json.dump(res,open("fixes.json","w")); print(len(T),"runs %.0f s"%(time.time()-t)); table(res,"lib")
