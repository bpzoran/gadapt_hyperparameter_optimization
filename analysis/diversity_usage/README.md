# How GAdapt uses its diversity measures: rate, selection and step (2026-12-26)

Results and conclusions: `docs/CAMPAIGN_STATE.md`, section "Diversity measures: rate, selection and step". gadapt 0.6.10 (vendored, equal to the library
repository), patched at run time. Run inside this folder with the project's Python; the scripts write their JSON to the current folder, the stored outputs are in `out/`.

- `bases.py` configurations and one run; `bench.py` replaces how many offspring are mutated and which ones; `rate1.py`, `screen.py`, `confirm.py`, `yoke.py` use it.
- `uplift.py` + `an1.py`, `an2.py`: every offspring is mutated by a coin flip and every measure is logged before (its raw log is not stored; about 2 minutes).
- `fixes.py`: the two defects of parent diversity fixed in the library's own rule. `step.py`: diversity as the mutation step
  (`step1.json` was made by an earlier version that had no `f` / `m` variants).
- `round.py`, `libbench.py`, `disc.py`: the changes in the library itself (offsets 6000, 5000, 7000). They import `bases.py` from the subfolders `old` / `new`, copies of it with
  the old (`git archive`) or the new library on the path.
- `aos.py scr`, `aos_conf.py <part> <workers> <configurations>`: the type of the variable mutation chosen by its history of success (offsets 8000, 9000); the matched control is the second stage
  of `aos_conf.py`. They use the subfolder `new`, too; `bases.py` there also needs the configurations `sep303` (`dvdiv-separable-20d-2000-shifted-area`) and `non78`
  (`067-nonseparable-20d-2000-shifted-area`).
- `aos2.py`, `aos2_conf.py`: the same with a reward for diversity (offsets 11000, 9000). `lc.py`, `lc_conf.py`: fixed and learned shares of the learned coordinates (offsets 10000, 12000); `lc_show.py` prints them.
- `dflt.py <workers> <small|big|step|exit>`, `dflt_show.py`, `dflt_time.py`: the learned coordinates 0.5 and `adaptive_step` as new defaults, alone and together (offset 13000; not about diversity). They use the subfolder `new`.
- `spr.py` (the spread-scaled step and its controls, screen, offset 14000), `spr_conf.py` (15000), `spr_50.py`, `spr_50b.py` (50 variables, 16000), `spr_tgt.py` (constant or diversity-driven success target, 17000);
  `spr_chk.py`, `spr_sd.py` are checks, `spr_show.py <files> "<reference;reference>"` prints the comparisons. They use the subfolder `new`.
- `lb.py`, `rt.py` (diversity relative to K generations ago): patches of the library, the arms are explained in the docstrings. `lb_chk.py` and `rt_chk.py` check them against the library (set `LB_EXACT=1`), `lb_scr.py`, `rt_scr.py` and
  `rt_conf.py` run them, `lb_show.py <files> "<reference;reference>"` prints the comparisons. `lb_scr.py` was stopped after its first part (`lb_scr20.json`).
  `rt2.py` tunes K together with the upper bound of mutated solutions (`rt2.py chk`, `rt2.py tune`; `rt2_show.py <file>` prints the grid), `rt2_conf.py` compares the finalists on new seeds.
- `tg.py` (`chk`, `tune`), `tg_conf.py`: the success target of adaptive_step by the diversity relative to K generations ago, tuned together with both ends of the target; `tg_rank.py <file>` ranks the settings, `lb_show.py` compares them.
- `yoke.py` reads `conf_dev.json` and `conf_held.json` from the current folder: copy them from `out/`.
- Seeds: `offset*100003 + function*1009 + run`, offsets 911, 1000 (screens), 2000 (fixes), 3000 (confirmation), 4000 (step). Shifts: instances 0-2 of the studies.
