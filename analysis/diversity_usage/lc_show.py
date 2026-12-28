from aos import *
f=sys.argv[1]; show([f],sys.argv[2].split(";"),False)
A={}; N={}
for b,c,fn,r,g,h,a,n in json.load(open(f)):
    c=c.split("(")[0]; A[c,b,fn,r]=math.log10(max(a,1e-300)); n=np.array(n)
    if c[0]=="L" and n.sum(): N.setdefault((c,b),[]).append(n[:,1]/np.maximum(n.sum(1),1))
C=sorted({k[0] for k in A}); cells=sorted({k[1:3] for k in A}); R=sorted({k[3] for k in A})
print("\nmean per configuration and function"); print(" "*38+" ".join(f"{c:>7s}" for c in C))
for b,fn in cells: print(f"{b:12s} {fn:25s}"+" ".join(f"{np.mean([A[c,b,fn,r] for r in R]):7.2f}" for c in C))
P=[c for c in C if c.startswith("p:")]
if len(P)>2:
    # headroom without selection bias: the best share is chosen on the other seeds
    def cv(level):
        o=[]
        for r in R:
            for b,fn in cells:
                S=[x for x in cells if (level=="all" or x[0]==b) and (level!="cell" or x==(b,fn))]
                m=min(P,key=lambda c:np.mean([A[(c,)+x+(q,)] for x in S for q in R if q!=r])); o.append(A[m,b,fn,r])
        return np.mean(o)
    print("best fixed share chosen on the other seeds: one for all %.2f, one per configuration %.2f, one per configuration and function %.2f"%(cv("all"),cv("base"),cv("cell")),"| fixed",{c:round(float(np.mean([A[(c,)+x+(r,)] for x in cells for r in R])),2) for c in C})
for k,v in N.items(): print("learned share per quarter",k,np.mean(v,0).round(2).tolist())
