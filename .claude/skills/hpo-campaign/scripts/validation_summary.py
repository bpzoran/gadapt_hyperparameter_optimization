"""Summary of validation files: the score of every candidate (baseline, top 1-3, extras) and its mean log10 gap per function.

Run from the repository root:
  .venv/bin/python .claude/skills/hpo-campaign/scripts/validation_summary.py results/pygad-random-*-blend-area_validation.json
  ... --configs        also print the configuration (the tuned parameters) of each candidate
  ... --best           one line per file: the best new candidate (top1-3), and the best of all if that is an extra
"""
import glob
import json
import sys

args = [a for a in sys.argv[1:] if not a.startswith("--")]
show_configs, best_only = "--configs" in sys.argv, "--best" in sys.argv
files = sorted({f for a in args for f in glob.glob(a)})
if not files:
    sys.exit("no validation file matches")
for path in files:
    candidates = json.load(open(path))["candidates"]
    name = path.split("/")[-1].replace("_validation.json", "")
    if best_only:
        new = min((k for k in candidates if k.startswith("top")), key=lambda k: candidates[k]["score"])
        best = min((k for k in candidates if k != "baseline"), key=lambda k: candidates[k]["score"])
        note = "" if best == new else f"   (best overall: {best}, {candidates[best]['score']:.3f})"
        print(f"{name:66s} new {candidates[new]['score']:8.3f}  {new}{note}")
        continue
    print(f"== {name}")
    for label, c in candidates.items():
        p = c.get("wilcoxon_p")
        p = "" if p is None or p != p else f"  p={p:.3g}"
        print(f"  {label:58s} {c['score']:8.3f}  better {c['problems_better']} worse {c['problems_worse']}{p}")
        print("      " + "  ".join(f"{fn.rsplit('-', 1)[0]} {d['mean_log_gap']:.2f}" for fn, d in c["problems"].items()))
        if show_configs and "config" in c:
            print(f"      config: {json.dumps(c['config'])}")
