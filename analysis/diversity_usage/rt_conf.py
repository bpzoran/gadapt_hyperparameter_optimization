"""New seeds. Default options with the limit raised to all offspring (K for the lookback, with matched constant shares Y), and the tuned rotated configuration."""
from rt import *
if __name__=="__main__":
    go(["default_sep","default_non"],["Bb","k100b","Bb!","k50b!","k75b!","k100b!","R5b!","R20b!","R100b!","R500b!","Y5b!","Y20b!","Y100b!","Y500b!"],4,41000,20,"rt_confD.json")
    go(["best_rot"],["Bb","R20v!","Y20v!","R200v!","Y200v!","J20v!","Z20v!","J20b","Z20b"],4,41000,20,"rt_confR.json")
