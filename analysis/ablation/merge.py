import json, sys
D = "analysis/ablation/"   # run from the repository root
a, b, c = (json.load(open(D + f)) for f in ("out_div.json", "out_div2.json", "out_div3.json"))
keep = ["196 as tuned (3 diversity rules)", "196 other diversity types, no cost diversity",
        "196 - all diversity rules", "196 - all diversity, dv normal_distribution"]
runs = [r for r in a["runs"] + b["runs"][:0] + c["runs"] if r[0] in keep] + [r for r in b["runs"] if r[0] == keep[3]]
configs = {k: ({**a["configs"], **b["configs"], **c["configs"]})[k] for k in keep}
json.dump({"configs": configs, "budget": a["budget"], "levels": a["levels"], "runs": runs}, open(D + "out_merged.json", "w"))
print(len(runs))
