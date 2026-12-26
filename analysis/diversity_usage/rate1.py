from bench import *
if __name__=="__main__":
    i=int(sys.argv[1]); bs=[["default_sep","default_non","pmrcost_sep"],["pmrcost_non","divall_non","pmrcol_as_non"]][i]
    c=["0|random|1"]+[f"1|random|{s}" for s in (.05,.25,.5,1)]
    table(go(bs,c,4,1000,f"rate1_{i}.json"),"1|random|0.5")
