# How GAdapt uses its diversity measures: rate, selection and step (2026-12-26)

Results and conclusions: `docs/CAMPAIGN_STATE.md`, section "Diversity measures: rate, selection and step". gadapt 0.6.10 (vendored, equal to the library
repository), patched at run time. Run inside this folder with the project's Python; the scripts write their JSON to the current folder, the stored outputs are in `out/`.

- `bases.py` configurations and one run; `bench.py` replaces how many offspring are mutated and which ones; `rate1.py`, `screen.py`, `confirm.py`, `yoke.py` use it.
- `uplift.py` + `an1.py`, `an2.py`: every offspring is mutated by a coin flip and every measure is logged before (its raw log is not stored; about 2 minutes).
- `fixes.py`: the two defects of parent diversity fixed in the library's own rule. `step.py`: diversity as the mutation step
  (`step1.json` was made by an earlier version that had no `f` / `m` variants).
- `round.py`, `libbench.py`, `disc.py`: the changes in the library itself (offsets 6000, 5000, 7000). They import `bases.py` from the subfolders `old` / `new`, copies of it with
  the old (`git archive`) or the new library on the path.
- `yoke.py` reads `conf_dev.json` and `conf_held.json` from the current folder: copy them from `out/`.
- Seeds: `offset*100003 + function*1009 + run`, offsets 911, 1000 (screens), 2000 (fixes), 3000 (confirmation), 4000 (step). Shifts: instances 0-2 of the studies.
