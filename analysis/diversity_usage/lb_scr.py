from lb import *
D=["default_sep","default_non"]
A20=["base","con5","v1"]+[f"{r}{k}" for r in "TQ" for k in(0,5,20,100,500,2000)]+["I20","I500"]+[f"{r}{k}" for r in "WSRNA" for k in(20,500)]+[f"c{r}{k}" for r in "SRN" for k in(20,500)]
A50=["base","con5","v1"]+[f"{r}{k}" for r in "TQ" for k in(0,20,100,500,2000)]+["I100","W500","A500","cS20","cS500"]
AT=["base"]+[f"{r}{k}" for r in "WSRNA" for k in(20,500)]
if __name__=="__main__":
    go(D,A20,2,21000,20,"lb_scr20.json"); go(["divall_sep","divall_non","divall_rot","sep303"],AT,1,21000,20,"lb_scrT.json"); go(D,A50,2,21000,50,"lb_scr50.json")
