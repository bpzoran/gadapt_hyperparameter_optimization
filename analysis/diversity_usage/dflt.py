"""Candidate defaults: D = library defaults, LC = learned_coordinates_probability 0.5, AS = decision_variable_mutation "adaptive_step", LC+AS = both.
Parts: small (2-20 variables, 2000 evaluations per variable), big (50 variables), step (100 steps per variable, 500 evaluations per variable), exit (the normal exit rules, capped at 5000 evaluations per variable: adaptive_step on Rosenbrock practically never stops)."""
import sys,os; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),"new"))
from bases import *; import time; from multiprocessing import Pool
ARM={"D":{},"LC":dict(learned_coordinates_probability=.5),"AS":dict(decision_variable_mutation="adaptive_step"),"LC+AS":dict(learned_coordinates_probability=.5,decision_variable_mutation="adaptive_step")}
EX={"default exit":{}, "min_cost 20":dict(exit_check="min_cost",max_attempt_no=20)}
FR=(.05,.1,.25,1.)
class Rec(TargetRecorder):
    def __init__(self,f,opt,cp): super().__init__(f,opt); self.cp=cp; self.best=math.inf; self.at={}
    def __call__(self,x):
        v=super().__call__(x); self.best=min(self.best,float(v)-self.optimum)
        if self.calls in self.cp: self.at[self.calls]=self.best
        return v
def task(a):
    part,tr,fn,n,r,arm,ex=a; from gadapt.ga import GA
    B=(500 if part=="step" else 2000)*n; cp=[int(f*B) for f in FR]; pr=get_problem(f"{fn}-{n}"); rec=Rec(pr.cost_function(tr,r%4),pr.optimum,cp)
    seed=(13000*100003+(SEP+NON).index(fn)*1009+n*101+r+(50000 if "rot" in tr else 0))%(2**31-1); random.seed(seed); np.random.seed(seed)
    o=dict(ARM[arm]); o.update(EX[ex] if part=="exit" else dict(exit_check="evaluations",max_evaluations=B))
    if part=="exit": o["max_evaluations"]=5000*n
    t=time.process_time()
    ga=GA(cost_function=rec,timeout=GADAPT_TIMEOUT_SECONDS,**o)
    for lo,hi in pr.bounds: ga.add(min_value=lo,max_value=hi,step=round((hi-lo)/100,6) if part=="step" else None)
    res=ga.execute()
    if not res.success: raise RuntimeError(str(res.message))
    gap=float(res.min_cost)-pr.optimum
    return dict(part=part,tr=tr,fn=fn,n=n,r=r,arm=arm,ex=ex,gap=gap,calls=rec.calls,at=[rec.at.get(c,rec.best) for c in cp],area=area_gap(gap,rec.curve,B),cpu=time.process_time()-t)
T2=("shifted","shifted_rotated")
def jobs(part):
    if part=="small": return [(part,tr,fn,n,r,a,"") for n in(20,10,5,2) for tr in T2 for fn in SEP+NON for r in range(5) for a in ARM]
    if part=="big": return [(part,tr,fn,50,r,a,"") for tr in T2 for fn in SEP+NON for r in range(3) for a in ARM]
    if part=="step": return [(part,"shifted",fn,n,r,a,"") for n in(20,5) for fn in SEP+NON for r in range(8) for a in("D","AS")]
    return [(part,tr,fn,n,r,a,e) for e in EX for n in(20,5) for tr in T2 for fn in SEP+NON for r in range(5) for a in ARM]
if __name__=="__main__":
    w=int(sys.argv[1])
    for part in sys.argv[2:]:
        t=time.time(); J=jobs(part)
        res=[]
        with Pool(w) as p:
            for x in p.imap(task,J,chunksize=1):
                res.append(x)
                if len(res)%50==0: print(part,len(res),"of",len(J),"%.0f s"%(time.time()-t),flush=True)
        json.dump(res,open(f"dflt_{part}.json","w")); print(part,len(J),"runs %.0f s"%(time.time()-t),flush=True)
