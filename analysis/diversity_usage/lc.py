"""Share of the offspring that get the learned coordinates instead of the ordinary mutation (learned_coordinates_probability).
p:<x> = fixed; L:imp / L:sr = learned from the improvement / the success rate of the last 100 mutated offspring (probability matching, 0.1 to 0.9); m:(x) = the matched fixed share."""
import sys,os; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),"new"))
from bases import *; import time; from collections import deque; from multiprocessing import Pool
from gadapt.execution.ga_executor import GAExecutor
_fc=GAExecutor.find_costs; ST={}
def find_costs(self):
    new=[c for c in self.population if math.isnan(c.cost_value) and c.is_mutated and c.parent_values is not None]; _fc(self); R=ST.get("range",0.); t=min(3,int(4*self.population.number_of_evaluations/40000))
    for c in new:
        if math.isnan(c.cost_value) or math.isnan(c.parent_cost_value): continue
        k=int(c.learned_step is not None); z=max(0.,c.parent_cost_value-c.cost_value); ST["win"].append((k,float(z>0) if ST["rule"]=="sr" or not R>0 else min(z/R,1.))); ST["n"][t,k]+=1
    k=[c.cost_value for c in self.population if not math.isnan(c.cost_value)]; ST["range"]=max(k)-min(k)
    if ST["rule"] in("imp","sr") and ST["win"]:
        a=np.array(ST["win"]); q=[a[a[:,0]==i,1].mean() if (a[:,0]==i).any() else None for i in(0,1)]; q=[max(x for x in q if x is not None) if y is None else y for y in q]
        self.learned_coordinates.probability=.1+.8*(q[1]/sum(q) if sum(q)>0 else .5)
def task(a):
    b,cfg,fn,r,offset=a; g,o=base(b); kind,_,x=cfg.partition(":"); ST.clear(); ST.update(rule=x,win=deque(maxlen=100),n=np.zeros((4,2))); GAExecutor.find_costs=find_costs
    o["learned_coordinates_probability"]=.5 if kind=="L" else float(x.strip("()"))
    gap,h,ar=run(o,g,fn,r,offset); return b,cfg,fn,r,gap,h[-8],ar,ST["n"].tolist()
if __name__=="__main__":
    BS=["best_rot","divall_rot","default_sep","default_non","divall_non"]; t=time.time()
    T=[(b,c,fn,r,10000) for b in BS for fn in G[base(b)[0]][1] for r in range(2) for c in("p:0","p:0.25","p:0.5","p:0.75","p:1","L:imp","L:sr")]
    with Pool(7) as p: res=p.map(task,T,chunksize=1)
    json.dump(res,open("lc_scr.json","w")); print(len(T),"runs %.0f s"%(time.time()-t))
