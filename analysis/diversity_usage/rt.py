"""Mutation rate (share of the offspring that is mutated) by the diversity relative to K generations ago. Patch of the two diversity rules of population_mutation_rate, the rest of the configuration stays.
Arm = <form><K><rule>[!][s], r = diversity now / diversity K generations ago, clipped to [0, 1] (K = 0: relative to the first population)
 form R = 1 - r (the library's formula: more mutation while the diversity falls)   J = r (more mutation while it is steady)   k = constant share K %   Y = constant: the mean share of the R run with the same seed   Z = the same for J
 rule c = only "cost_diversity", v = only "variable_columnar_diversity", b = the rules of the configuration
 !  = limit 100 % and at most all offspring    s = adaptive_step alone with a constant success target of 5 % instead of the configuration's mutators     B<rule> = the library's own rule, base = nothing changed"""
import lb; from lb import *
NC,NV=(RC,"_get_number_of_mutation_candidate_solutions"),(RV,"_get_number_of_mutation_candidate_solutions"); O2={k:getattr(*k) for k in(NC,NV)}
S={}
def num(kind):
    def f(self):
        p=self.population; m=self.max_number_of_mutation_candidate_solutions; L=S["form"]=="B"; off=sum(1 for c in p if math.isnan(c.cost_value) and not c.is_immigrant and c.population_generation==p.population_generation)
        if S["cap"] and not L: m=min(m,off)
        if L: n=O2[NC if kind=="c" else NV](self)
        else:
            if S["form"]=="k": x=S["K"]/100
            elif S["form"] in "YZ": x=S["mean"][kind]
            else:
                r=(p.relative_cost_diversity_coefficient if S["K"]==0 else p.recent_relative_cost_diversity_coefficient) if kind=="c" else 1-ga_utils.get_columnar_diversity_rate(p) if S["K"]==0 else float(np.mean(list(ST["rec"].values())))
                if math.isnan(r): r=1.
                x=1-r if S["form"]=="R" else r
                S["x"][kind].append(x)
            n=round(x*m)
        S["sh"][min(3,int(4*p.number_of_evaluations/ST["B"]))]+=(min(n,off),off); return n
    return f
def one(b,arm,fn,r,off,n):
    g,o=base(b); B=2000*n; m=re.fullmatch(r"([RJYZkB])(\d*)([cvb])(!?)(s?)",arm) if arm!="base" else None
    form,K,rule,ex_,st=m.groups() if m else("B","","b","",""); K=int(K or 0)
    setup(o,"con5" if st else "base",B,r); S.update(form=form,K=K,cap=ex_=="!",x={"c":[],"v":[]},sh=np.zeros((4,2)))
    for k,f in O2.items(): setattr(*k,f)
    if rule!="b": o["population_mutation_rate"]={"c":"cost_diversity","v":"variable_columnar_diversity"}[rule]
    if ex_: o["percentage_of_mutation_candidate_solutions"]=100.
    if arm!="base" or os.environ.get("RT_LOG"): RC._get_number_of_mutation_candidate_solutions=num("c"); RV._get_number_of_mutation_candidate_solutions=num("v")
    if form in "RJ" and K:
        ST["K"]=K; VU._update_decision_variables=upd
        def ini(self,lookback=None): ORG[(CU,"__init__")](self,lookback=K)
        CU.__init__=ini
    gap,h,ar=run(o,g,fn,r,off,n=n,budget=B); return gap,h[-8],ar,ST["pop"].population.population_generation
def task(a):
    b,arm,fn,r,off,n=a
    if arm[0] in "YZ":
        one(b,{"Y":"R","Z":"J"}[arm[0]]+arm[1:],fn,r,off,n); S["mean"]={k:float(np.mean(v)) if v else 0. for k,v in S["x"].items()}
    gap,h8,ar,gen=one(b,arm,fn,r,off,n); q=S["sh"]
    return b,arm,fn,r,gap,h8,ar,n,(q[:,0]/np.maximum(q[:,1],1)).round(4).tolist(),gen
def go(bs,arms,seeds,off,n,out,w=14):
    t=time.time(); T=[(b,a,fn,r,off,n) for r in range(seeds) for b in bs for fn in G[base(b)[0]][1] for a in arms]; res=[]
    with Pool(w) as p:
        for x in p.imap(task,T,chunksize=1):
            res.append(x)
            if len(res)%100==0: print(out,len(res),"of",len(T),"%.0f s"%(time.time()-t),flush=True)
    json.dump(res,open(out,"w")); print(out,len(T),"runs done %.0f s"%(time.time()-t),flush=True)
