"""Which diversity rule of the 20-variable full8-0613 winners (non-separable, rotated) helps the most.

Two views of every rule that a winner uses, nothing tuned again, random where nothing is left:
  "without <rule>"  the winner with that rule switched off (what is lost)
  "only <rule>"     the winner with every OTHER diversity rule switched off (what the rule does on its own)
Same seeds and shifts as compare.py, whose rows are reused for "winner", "winner_no_diversity" (every rule off) and
"without directional" (compare's "winner_off"). Output: out/rules_20d.jsonl; a rerun skips the finished runs.

    PYTHONPATH=vendor/gadapt-0.6.13:. .venv/bin/python analysis/directional_diversity_tuned/rules.py [workers]
"""
import gc
import json
import multiprocessing as mp
import os
import sys

import gadapt_hpo  # noqa: F401  before numpy: it limits the math libraries to one thread in each worker
import numpy as np
import optuna
from scipy.stats import wilcoxon

import compare as c
from gadapt_hpo.benchmarks.registry import problems_for
from gadapt_hpo.reporting import load_settings

HERE = os.path.dirname(os.path.abspath(__file__))
DIMENSIONS = 20


def _adapts(config):
    return config.get("co_columnar") or config.get("co_cost_diversity")


# rule -> (whether the configuration uses it, the flags that switch it off)
RULES = {
    "directional": (lambda k: k.get("directional_diversity_probability", 0) > 0, dict(directional_diversity_probability=0.0)),
    "pmr cost": (lambda k: k.get("pmr_cost_diversity"), dict(pmr_cost_diversity=False)),
    "pmr columnar": (lambda k: k.get("pmr_columnar"), dict(pmr_columnar=False)),
    "parent selection": (lambda k: "parent_diversity" in str(k.get("population_mutation_selection")),
                         dict(population_mutation_selection="random")),
    "csr columnar": (lambda k: k.get("csr_columnar"), dict(csr_columnar=False)),
    "columnar selection": (lambda k: "columnar" in str(k.get("candidate_solution_mutation_selection")),
                           dict(candidate_solution_mutation_selection="random")),
    "dv columnar": (lambda k: k.get("dv_columnar"), dict(dv_columnar=False)),
    "dv cost": (lambda k: k.get("dv_cost_diversity"), dict(dv_cost_diversity=False)),
    "crossover diversity": (_adapts, dict(co_columnar=False, co_cost_diversity=False)),
    "as target": (lambda k: k.get("as_diversity_target"), dict(as_diversity_target=False)),
}


def switched_off(config, rules):
    k = dict(config)
    for rule in rules:
        k.update(RULES[rule][1])
    if not (k.get("pmr_random") or k.get("pmr_strict") or k.get("pmr_cost_diversity") or k.get("pmr_columnar")):
        k["pmr_random"] = True
    if not (k.get("csr_random") or k.get("csr_strict") or k.get("csr_adaptive_step") or k.get("csr_columnar")):
        k["csr_random"] = True
    if not any(k.get(f) for f in ("dv_random", "dv_normal_distribution", "dv_adaptive_step", "dv_columnar", "dv_cost_diversity")):
        k["dv_random"] = True
    if _adapts(config) and not _adapts(k):
        k["crossover_probability"] = (config["crossover_min_probability"] + config["crossover_max_probability"]) / 2
    return k


def winner(study):
    with open(f"results/{study}_validation.json") as f:
        candidates = json.load(f)["candidates"]
    return candidates[min((x for x in candidates if x.startswith("top")), key=lambda x: candidates[x]["score"])]["config"]


def variants(config):
    used = [rule for rule, (uses, _) in RULES.items() if uses(config)]
    assert c.tuned(switched_off(config, used)) == c.tuned(c.without_diversity(config)), "not the same as compare.py"
    result = {f"without {rule}": c.tuned(switched_off(config, [rule])) for rule in used if rule != "directional"}
    result.update({f"only {rule}": c.tuned(switched_off(config, [o for o in used if o != rule])) for rule in used})
    return used, result


def table(title, rows, reference, sign):
    """rows: (variant, scores, solved). difference = sign * (variant - reference), so that above 0 always means the rule helps."""
    stats = []
    for name, s, solved in rows:
        d = sign * (s - reference)
        boot = np.random.default_rng(0).choice(d, (10000, len(d))).mean(axis=1)
        stats.append(dict(name=name, score=s.mean(), solved=solved, gain=d.mean(), low=np.quantile(boot, 0.025),
                          high=np.quantile(boot, 0.975), helps=int((d > 0).sum()), hurts=int((d < 0).sum()),
                          p=wilcoxon(d).pvalue if np.any(d != 0) else 1.0))
    running = 0.0
    for rank, x in enumerate(sorted(stats, key=lambda x: x["p"])):
        running = max(running, min(1.0, (len(stats) - rank) * x["p"]))
        x["holm"] = running
    print(f"  {title}")
    for x in sorted(stats, key=lambda x: -x["gain"]):
        print(f"    {x['name']:28} score {x['score']:7.3f}  solved {x['solved']:3d}  rule's gain {x['gain']:+.3f} "
              f"({x['low']:+.3f} to {x['high']:+.3f})  helps {x['helps']:3d} hurts {x['hurts']:3d}  Holm p {x['holm']:.2g}")


def summary(out):
    rows = [json.loads(line) for line in open(out)]
    print(f"{len(rows)} new runs, {sum('error' in r for r in rows)} errors")
    rows += [json.loads(line) for line in open(os.path.join(HERE, "out", f"compare_{DIMENSIONS}d.jsonl"))]
    data = {(r["group"], r["arm"], r["problem"], r["run"]): r for r in rows if "error" not in r}
    for group in c.GROUPS:
        keys = sorted({(k[2], k[3]) for k in data if k[0] == group and k[1] == "winner"})
        scores = lambda arm: np.array([data[(group, arm, p, r)]["score"] for p, r in keys])
        solved = lambda arm: sum(data[(group, arm, p, r)]["gap"] <= 1e-8 for p, r in keys)
        used = USED[group]
        full, none = scores("winner"), scores("winner_no_diversity")
        print(f"\n{group}: {len(keys)} paired runs; rules used: {', '.join(used)}")
        print(f"  winner {full.mean():.3f} solved {solved('winner')}; every rule off {none.mean():.3f} solved {solved('winner_no_diversity')}")
        name = lambda rule: "winner_off" if rule == "directional" else f"without {rule}"
        table("removed from the winner (gain = without - winner):", [(f"without {r}", scores(name(r)), solved(name(r))) for r in used], full, 1)
        table("as the only diversity rule (gain = every rule off - only):",
              [(f"only {r}", scores(f"only {r}"), solved(f"only {r}")) for r in used], none, -1)


if __name__ == "__main__":
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else (os.cpu_count() or 1)
    out = os.path.join(HERE, "out", f"rules_{DIMENSIONS}d.jsonl")
    studies = {g: f"gadapt-0613-{label}-{DIMENSIONS}d-2000-{transform}-area" for g, (label, transform, _) in c.GROUPS.items()}
    c.SETTINGS = {g: load_settings(optuna.load_study(study_name=s, storage=f"sqlite:///results/{s}.db")) for g, s in studies.items()}
    built = {g: variants(winner(s)) for g, s in studies.items()}
    USED = {g: used for g, (used, _) in built.items()}
    c.ARMS = {g: arms for g, (_, arms) in built.items()}
    done = set()
    if os.path.exists(out):
        for line in open(out):
            r = json.loads(line)
            if "error" not in r:
                done.add((r["group"], r["arm"], r["problem"], r["run"]))
    todo = [(g, arm, problem.name, index, run)
            for g, settings in c.SETTINGS.items() for index, problem in enumerate(problems_for(settings))
            for run in range(c.GROUPS[g][2]) for arm in c.ARMS[g]]
    todo = [t for t in todo if (t[0], t[1], t[2], t[4]) not in done]
    print(f"{len(todo)} runs to do ({len(done)} done)", flush=True)
    gc.collect()
    gc.freeze()  # before forking, as in compare.py
    with mp.get_context("fork").Pool(workers) as pool, open(out, "a") as f:
        for row in pool.imap_unordered(c.task, todo, chunksize=1):
            f.write(json.dumps(row) + "\n")
            f.flush()
            if "error" in row:
                print("error:", row, flush=True)
    summary(out)
