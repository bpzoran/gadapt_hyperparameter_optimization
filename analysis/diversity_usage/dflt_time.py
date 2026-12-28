"""Process time of the library defaults (D) and the learned coordinates (LC), one run at a time, 10,000 evaluations."""
from dflt import *
if __name__=="__main__":
    from gadapt.ga import GA
    for n in(5,10,20,50):
        T={"D":[],"LC":[]}
        for r in range(2):
            for fn in("sphere","rosenbrock"):
                for a in(("D","LC") if r%2 else("LC","D")):
                    pr=get_problem(f"{fn}-{n}"); f=pr.cost_function("shifted",0); random.seed(r); np.random.seed(r)
                    ga=GA(cost_function=f,exit_check="evaluations",max_evaluations=10000,**ARM[a])
                    for lo,hi in pr.bounds: ga.add(min_value=lo,max_value=hi)
                    t=time.process_time(); ga.execute(); T[a].append(time.process_time()-t)
        print(n,"variables: D %.2f s, LC %.2f s, ratio %.2f (pairs %s)"%(np.mean(T["D"]),np.mean(T["LC"]),sum(T["LC"])/sum(T["D"])," ".join("%.2f"%(b/a) for a,b in zip(T["D"],T["LC"]))),flush=True)
