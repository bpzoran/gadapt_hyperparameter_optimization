"""Success target of adaptive_step (the only mutator), K tuned together with both ends of the target. Arm = <rule><K>@<low>:<high> in percent, or con<x> (constant target x %, no diversity).
 T = cost diversity, Q = columnar diversity (one target per variable), P = Q shuffled between the variables, I = T inverted; K generations ago, 0 = the first population (see lb.py). The library has high = 20.
 tuned:<arm> = the configuration's own mutators, only the target changes (for configurations with adaptive_step)."""
import lb; from lb import *
def task3(a):
    b,arm,fn,r,off,n=a; keep=arm.startswith("tuned:"); q=arm[6:] if keep else arm; g,o=base(b); dvm=o.get("decision_variable_mutation"); lb.LO,lb.HI=.05,.2; AS.TARGET_SUCCESS_RATE=.2
    if "@" in q: q,x=q.split("@"); lb.LO,lb.HI=[float(v)/100 for v in x.split(":")]; AS.TARGET_SUCCESS_RATE=lb.HI
    B=2000*n; setup(o,q,B,r)
    if keep and dvm: o["decision_variable_mutation"]=dvm
    gap,h,ar=run(o,g,fn,r,off,n=n,budget=B); t=ST["t"]
    return b,arm,fn,r,gap,h[-8],ar,n,(t[:,0]/np.maximum(t[:,1],1)).round(4).tolist(),ST["pop"].population.population_generation
def go3(bs,arms,seeds,off,n,out,w=14):
    t=time.time(); T=[(b,a,fn,r,off,n) for r in range(seeds) for b in bs for fn in G[base(b)[0]][1] for a in arms]; res=[]
    with Pool(w) as p:
        for x in p.imap(task3,T,chunksize=1):
            res.append(x)
            if len(res)%100==0: print(out,len(res),"of",len(T),"%.0f s"%(time.time()-t),flush=True)
    json.dump(res,open(out,"w")); print(out,len(T),"runs done %.0f s"%(time.time()-t),flush=True)
D=["default_sep","default_non"]; R4=["1:10","1:20","5:10","5:20"]
A20=[f"con{x}" for x in(1,2,5,10,15,20)]+[f"T0@{x}:20" for x in(1,2,5,10)]+[f"{r}{k}@{x}" for r in "TQ" for k in(5,20,100,500) for x in R4]+["Q0@1:20","Q0@5:20"]
A50=[f"con{x}" for x in(1,2,5,10)]+["T0@1:20","T0@5:20"]+[f"T{k}@{x}" for k in(20,100,500) for x in R4]+[f"Q{k}@{x}" for k in(20,500) for x in("1:10","5:10")]
def one(a):
    lb.LO,lb.HI=.05,.2; AS.TARGET_SUCCESS_RATE=.2                                  # nothing left over from the previous run in this process
    if a[1][0]=="=": return a,lb.task((a[0],a[1][1:])+a[2:])[4]
    return a,task3(a)[4]
if __name__=="__main__":
    if sys.argv[1]=="chk":
        F=[(b,fn) for b in D for fn in G[base(b)[0]][1][:3]]; E=[("T20@5:20","=T20"),("Q20@5:20","=Q20"),("T0@5:20","=T0"),("con20","=v1"),("T20@5:5","con5"),("Q20@5:5","con5"),("T20@5:20","T20@5:10"),("T20@1:20","T20@5:20"),("I20@5:20","T20@5:20")]
        with Pool(14) as p: R=dict(p.imap(one,[(b,x,fn,1,77,10) for b,fn in F for x in sorted({y for e in E for y in e})],chunksize=1))
        print(" ".join(f"{x} vs {y}: {sum(R[(b,x,f,1,77,10)]==R[(b,y,f,1,77,10)] for b,f in F)}/6;" for x,y in E)); print("gaps of 0:",sum(v==0 for v in R.values()),"of",len(R))
    else: go3(D,A20,3,71000,20,"tg_tune20.json"); go3(D,A50,2,71000,50,"tg_tune50.json")
