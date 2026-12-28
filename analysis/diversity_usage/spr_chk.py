from spr import *
if __name__=="__main__":
    # the patched v1 must equal the unpatched adaptive_step
    for b,fn in(("default_sep","rastrigin"),("divall_non","ackley"),("sep303","levy")):
        J=[(b,c,fn,0,14000) for c in("lib:adaptive_step","v1","vs","vsb","g1","gs","gsb","gp")]
        with Pool(8) as p: R=p.map(task,J,chunksize=1)
        print(b,fn,"identical",R[0][4:7]==R[1][4:7])
        for x in R: print("  %-18s gap %.1e"%(x[1],x[4]), "" if not x[7] else "success "+" ".join("%.0f%%"%(100*a/max(n,1)) for a,n in x[7]["n"])+"  log10 factor/spread at 0,25,50,75%: "+" ".join("%.1f/%.1f"%tuple(v) for k,v in sorted(x[7]["log"].items())))
