"""Confirmation: 10 configurations (HELD: not used in the screen), 4 new seeds. vn1 is the main control without diversity, chosen before the run."""
from spr import *
HELD=["pmrcost_sep","pmrcost_non","divall_rot","non78","pmrcol_as_non"]
CF=["v1","vs","vp","vn1","vn0.5","vn2","lib:cost_diversity, random"]
if __name__=="__main__": go(HELD,CF,4,15000,"spr_conf_held.json"); go(DEV,CF,4,15000,"spr_conf_dev.json")
