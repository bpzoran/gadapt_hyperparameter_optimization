# Ablations of GAdapt separable trial 196 (20 variables, 2,000 evaluations per variable)

Paired runs on common seeds (10 per function, 50 per group). Run from the repository root with the campaign's environment:

    <python> campaign.py python analysis/ablation/run_div.py 14 analysis/ablation/out_div.json
    <python> analysis/ablation/analyze_div.py analysis/ablation/out_div.json

| Script | Output | Question |
|---|---|---|
| run.py, analyze.py | out.json | does parent-diversity mutation selection slow early convergence and help late? (no effect: ratios ~1, p >= 0.23) |
| run_div.py | out_div.json | leave-one-out of trial 196's three diversity rules, and all of them |
| run_div2.py | out_div2.json | the same with normal-distribution variable mutation instead of random |
| run_div3.py | out_div3.json | the "opposite": columnar and parent diversity instead of cost diversity |
| merge.py | out_merged.json | the four main variants in one file for analyze_div.py |

Results are summarized in docs/CAMPAIGN_STATE.md. `<python>` is .venv/bin/python (macOS/Linux) or .venv\Scripts\python (Windows).
