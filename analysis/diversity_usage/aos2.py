"""Like aos.py (pool B, one type per offspring), but the reward can include diversity (idea: Maturana & Saubion 2008, Compass).
Q = improvement as in aos.py; D = d / (d + m), d = distance of the offspring to the nearest survivor (other than itself), m = mean nearest-neighbour distance of the
survivors (variables relative to their range); SD = D if the offspring survived, else 0. Each is averaged per type and divided by the best type.
Rules: imp = Q; nov = Q/2 + D/2; snv = SD; csn = Q/2 + SD/2; cst = (1-w) Q + w D, w = min(1, generations without improvement / 20)."""
import aos; from aos import *
_fc0=aos._fc
def probs():
    K=ST["K"]; rule=ST["rule"]
    if rule=="uni": return np.full(K,1/K)
    if rule.startswith("mix"): return ST["mix"]
    if ST["dirty"]:
        ST["dirty"]=False; a=np.array(ST["win"],float).reshape(-1,4); ty=a[:,0]
        def comp(j):
            q=np.array([a[ty==k,j].mean() if (ty==k).any() else np.nan for k in range(K)]); return np.where(np.isnan(q),np.nanmax(q) if len(a) else 1.,q)
        n=lambda q: q/q.max() if q.max()>0 else np.zeros(K)
        w=min(1.,ST.get("stag",0)/20)
        q={"imp":lambda:comp(1),"nov":lambda:n(comp(1))+n(comp(2)),"snv":lambda:comp(3),"csn":lambda:n(comp(1))+n(comp(3)),"cst":lambda:(1-w)*n(comp(1))+w*n(comp(2))}[rule]()
        s=q.sum(); m=.2/K; ST["p"]=np.full(K,1/K) if not s>0 or not np.isfinite(s) else m+(1-K*m)*q/s
    return ST["p"]
def find_costs(self):
    new=[c for c in self.population if math.isnan(c.cost_value) and getattr(c,"_ty",None) is not None]; _fc0(self)
    if "low" not in ST:
        dv=[v.decision_variable for v in next(iter(self.population))]; ST["low"]=np.array([v.min_value for v in dv]); ST["rg"]=np.array([v.max_value for v in dv])-ST["low"]
    X=lambda cs:(np.array([[v.value for v in c] for c in cs])-ST["low"])/ST["rg"]
    R=ST.get("range",0.); t=min(3,int(4*self.population.number_of_evaluations/ST["B"])); new=[c for c in new if not math.isnan(c.cost_value)]
    if new:
        if ST["rule"] in("uni","imp") or ST["rule"].startswith("mix"): D=np.zeros(len(new)); alive=D
        else:
            sv=list(self.population); S=X(sv); pos={id(c):i for i,c in enumerate(sv)}; N=X(new)
            dist=lambda A,B: np.sqrt(((A[:,None]-B[None])**2).sum(2))
            q=dist(S,S); np.fill_diagonal(q,np.inf); m=q.min(1); m=m[np.isfinite(m)].mean() if len(sv)>1 else 0.
            e=dist(N,S); alive=np.array([id(c) in pos for c in new],float)
            for i,c in enumerate(new):
                if id(c) in pos: e[i,pos[id(c)]]=np.inf
            d=e.min(1); D=np.where(np.isinf(d),1.,d/np.maximum(np.where(np.isinf(d),1.,d)+m,1e-300))
        for c,x,al in zip(new,D,alive):
            z=max(0.,c.parent_cost_value-c.cost_value); ST["win"].append((c._ty,min(z/R,1.) if R>0 else float(z>0),x,x*al)); ST["n"][t,c._ty]+=1
        ST["dirty"]=True
    k=[c.cost_value for c in self.population if not math.isnan(c.cost_value)]; ST["range"]=max(k)-min(k); ST["stag"]=self.population.generations_without_improvement
aos.probs=probs; aos.find_costs=find_costs
DEV=["default_sep","default_non","divall_sep","divall_non","sep303"]
def par(T,f,w,out):
    t=time.time()
    with Pool(w) as p: res=p.map(f,T,chunksize=1)
    json.dump(res,open(out,"w")); print(out,len(T),"runs %.0f s"%(time.time()-t),flush=True); return res
def task2(a): return aos.task(a)
if __name__=="__main__":
    par([(b,"B:"+c,fn,r,11000) for b in DEV for fn in G[base(b)[0]][1] for r in range(2) for c in("uni","imp","nov","snv","csn","cst")]+[(b,"alone:adaptive_step",fn,r,11000) for b in DEV for fn in G[base(b)[0]][1] for r in range(2)],task2,7,"aos2_scr.json")
    show(["aos2_scr.json"],["B:uni","alone:adaptive_step"])
