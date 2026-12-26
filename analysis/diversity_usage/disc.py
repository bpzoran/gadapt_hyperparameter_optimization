import sys,os; W=sys.argv[1]; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),W))
from bases import *; from multiprocessing import Pool; import time
def t(a):
    fn,r=a; g="sep" if fn in SEP else "non"; pr=get_problem(f"{fn}-20"); lo,hi=pr.bounds[0]; st=round((hi-lo)/100,6)
    gap,h,ar=run({},g,fn,r,7000,budget=10000,step=st); return "default, 100 steps","tuned "+W,fn,r,gap,None,max(gap,1e-12),0
if __name__=="__main__":
    s=time.time()
    with Pool(14) as p: res=p.map(t,[(f,r) for f in SEP+NON for r in range(8)],chunksize=1)
    json.dump(res,open(f"disc_{W}.json","w")); print(W,"%.0f s"%(time.time()-s))
