from rt import *
KS=(5,20,100,500,2000)
AD=["Bb","k25b","k50b","k75b","k100b"]+[f"{f}{k}b" for f in "RJ" for k in KS]+[f"B{r}" for r in "cv"]+[f"{f}{k}{r}" for r in "cv" for f in "RJ" for k in(5,50,500)]
AT=["Bb"]+[f"{f}{k}b" for f in "RJ" for k in(20,200)]+[f"{f}{k}{r}!" for r in "cv" for f in "RJ" for k in(20,200)]+["k25c!","k50c!"]
if __name__=="__main__":
    go(["default_sep","default_non"],AD,3,31000,20,"rt_scrD.json"); go(["divall_sep","divall_non","pmrcost_sep","pmrcost_non","pmrcol_as_non","sep303","best_rot"],AT,1,31000,20,"rt_scrT.json")
