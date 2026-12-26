from bench import *
DEV=["default_sep","default_non","divall_non","pmrcost_non","pmrcol_as_non","pmrcost_sep"]; HELD=["divall_sep","divall_rot","parent_as_rot","dvcost_rot","pmrcost_rot"]
C=["cost|random|1","1|random|0.5","1|random|1","cdec16|random|1","cdec16|struct!|1","pspread|-|1","pdec16|-|1"]
if __name__=="__main__":
    w=sys.argv[1]; go(DEV if w=="dev" else HELD,C,3 if w=="dev" else 2,3000,f"conf_{w}.json")
