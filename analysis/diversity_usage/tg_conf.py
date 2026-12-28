"""New seeds for the best settings of tg.py: 20 and 50 variables, 10 variables (not used in the tuning), and four configurations tuned with adaptive_step (their own other options).
con7 = about the mean target of T20@1:10; I = the same rule inverted; P5 = Q5 with the values shuffled between the variables."""
from tg import *
if __name__=="__main__":
    go3(D,["con5","con7","con10","con15","T20@1:10","I20@1:10","T20@5:20","T5@5:20","T0@5:20","Q5@5:20","P5@5:20"],8,81000,20,"tg_conf20.json")
    go3(D,["con5","con7","con15","T20@1:10","T0@5:20"],6,81000,10,"tg_conf10.json")
    go3(["best_rot","parent_as_rot","pmrcol_as_non","non78"],["tuned:"+x for x in("con20","con5","con7","T0@1.27:20","T0@5:20","T20@1:10","T20@5:20")],2,81000,20,"tg_confT.json")
    go3(D,["con2","con3","con5","con7","T0@5:20","T20@1:10","I20@1:10","T500@1:10","Q20@5:10"],6,81000,50,"tg_conf50.json")
