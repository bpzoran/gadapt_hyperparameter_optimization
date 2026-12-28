"""New seeds: every rule at its own best bound of rt2.py tune, the defaults, and constant numbers with about the same share as the lookback rule (k100b@11 for R20b@32, k100b@x0.8 for R20b@x4)."""
from rt2 import *
if __name__=="__main__":
    go2(["default_sep","default_non"],["R0b@8","R0b@12","R5b@32","R20b@16","R20b@32","R20b@64","R100b@32","R500b@12","k100b@8","k100b@11","k100b@12"],8,61000,20,"rt2_confD.json")
    go2(["pmrcost_sep","pmrcost_non"],["R0b@x1","R0b@x4","R20b@x1","R20b@x4","R20b@x8","R200b@x0.5","k100b@x0.5","k100b@x0.8","k100b@x4"],8,61000,20,"rt2_confT.json")
    go2(["default_sep","default_non"],["R0b@8","R0b@12","R20b@32","k100b@11","k100b@12"],3,61000,50,"rt2_conf50.json")
