"""How much the log10 spreads differ between the variables of one generation (standard deviation), by rule and configuration."""
import spr; from spr import *
def t(a):
    f=spr.find_costs; L=[]
    def fc(self):
        ST["sd"]=L; f(self)
    b,c,fn=a; spr.find_costs=fc
    try: x=task((b,c,fn,1,14500))
    finally: spr.find_costs=f
    n=len(L); return b,c,fn,"gap %.0e"%x[4],"sd of log10 spread, quarters:",[round(float(np.median(L[i*n//4:(i+1)*n//4])),2) for i in range(4)]
if __name__=="__main__":
    with Pool(12) as p:
        for x in p.imap(t,[(b,c,fn) for c in("vs","vp") for b in("default_sep","divall_non","divall_sep","sep303") for fn in(("rastrigin","levy") if "sep" in b else ("ackley","griewank"))]): print(*x)
    print("v1 still identical:",task(("default_sep","v1","sphere",0,14000))[4:7]==task(("default_sep","lib:adaptive_step","sphere",0,14000))[4:7])
