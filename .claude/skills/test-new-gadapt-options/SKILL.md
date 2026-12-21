---
name: test-new-gadapt-options
description: Test whether new GAdapt parameters or operators (from a new gadapt release, or a few options not tuned yet) improve the tuned configurations - find what is new, vendor the release, add a search space that is the latest one plus the new options, run a short warm-started tuning of the three 20-variable groups, read whether the options helped, and apply or record the result. Use it whenever the user mentions a new gadapt version or release, new or added GAdapt options, parameters, operators or tokens, and wants them tuned, tested, tried, evaluated or included in a search ("can you tune with the new options", "does the new parameter help", "gadapt 0.6.8 is out, test it"), even if they do not say "search space" or "warm start".
---

# Testing new GAdapt options with a short warm-started tuning

The question is narrow: do the new options make the current `_20d` GAdapt configurations better? So the study is not a full retune. It
starts from the configurations that are already good, adds the new options, and runs a short search (about 100 trials per group instead
of 250). The first time this was done was gadapt 0.6.7 (`adaptive_step_min_success_rate` and the `"adaptive_step"` selection of the
decision variables): space `full7`, strategy `gadapt_067`, studies `gadapt-067-*`. Use it as the worked example: the code is in
`gadapt_hpo/search_space.py` (the full7 section), `campaign.py` (`STRATEGIES`, `VENDORS`), `campaign_20d_2000.json` (`"gadapt_067"`), and
the result is in `docs/CAMPAIGN_STATE.md` ("GAdapt 0.6.7 retune"). Below, `NEW` stands for the new space (full8, ...), `KEY` for the
strategy and campaign-JSON key (gadapt_068, ...), and `<python>` for `.venv/bin/python` (macOS) or `.venv\Scripts\python.exe` (Windows).

Keep it cheap: the user cares about cost. Run the study in the background and do not poll it; you are told when it ends. One quick look
after the start (the first study's log line names the gadapt version) is enough.

## 1. Find what is new

- The GAdapt repository (on the first computer `../../gadapt_project/gadapt`): `git log`, the diff since the commit that bumped the
  previous version in `setup.py`, and the README and CLAUDE.md changes, which describe each option and its own benchmark.
- If the release is not in the local repository (or git cannot reach GitHub, as from the first computer's sandbox), read the commits on
  GitHub (`https://github.com/bpzoran/gadapt/commits/main`, `.../commit/<hash>.diff`) and the release on PyPI
  (`https://pypi.org/pypi/gadapt/<version>/json`).

Note for each new option: its values and default, whether it is off by default, what it needs (another operator; for 0.6.7 both needed
`"adaptive_step"` in decision_variable_mutation), and whether it is a diversity rule (0.6.7's target follows the cost diversity; its
selection does not). Also note behaviour changes of existing options: 0.6.6 changed the decay of the lower bound of the standard
deviation, so a configuration that uses the decay scores a little differently on 0.6.6 and later.

## 2. Vendor the release

The studies must run the exact release, not the editable repository. Download the PyPI sdist (pip and curl may not reach PyPI; a web fetch
of the file URL saves its bytes), check its sha256 against the PyPI JSON, unpack it into a new empty directory, then:

- copy its `gadapt/` folder to `vendor/gadapt-X.Y.Z/gadapt/` with LF line endings (the 0.6.7 sdist had CRLF);
- copy `PKG-INFO` to `vendor/gadapt-X.Y.Z/gadapt-X.Y.Z.dist-info/METADATA`, so `importlib.metadata` reports the version (the study
  records it);
- compare it with the GAdapt repository ignoring line endings (`diff -rq --strip-trailing-cr`): only the files of the new commits may differ.

Check: `PYTHONPATH=vendor/gadapt-X.Y.Z:. <python> -c "import importlib.metadata as m; print(m.version('gadapt'))"`. On Windows set
`$env:PYTHONPATH = "vendor\gadapt-X.Y.Z;."` first.

## 3. Add the search space

In `gadapt_hpo/search_space.py`, after the latest space, follow the full7 section:

- Each new option is a `Parameter` whose `active_if` is True only where it can change the run (what it needs). An option that is a number
  but also "off" gets a boolean flag plus the number, active only with the flag (`as_diversity_target` + `adaptive_step_min_success_rate`).
  A token added to an existing option string gets its own boolean flag (`csm_adaptive_step`), because an Optuna categorical must keep the
  same choices in every trial and the existing categorical is suggested before the operator it would need.
- Their "off" values go into a `V<N>_BASELINE_ONLY` dict that `complete_v5`, `is_v4` and the unknown-name check of `complete_v4` know.
- `_v4_options` passes each option to GAdapt only when it is on, so every other configuration still runs with older releases and gives
  the same seeded runs.
- Register the space in `SEARCH_SPACES`, `is_v6_space` (if it derives from full6), `SPACE_CONSTRAINTS` (keep the rule of at least one
  diversity mutation), the help text of `--search-space` in `gadapt_hpo/cli.py`, and `baseline_for` in `gadapt_hpo/strategies.py`.
- **`baseline_for(NEW)` must contain every parameter of the space.** With 0.6.7 it did not, and the validation crashed (KeyError in
  `format_config`) only after all its runs, and only in the groups whose winner used the prerequisite operator. The check script below
  tests this.
- Tests in `tests/test_project.py`: the set of `SEARCH_SPACES`; the new options appear only where they are active and are passed only
  when on; the baseline has every parameter.

## 4. The study: strategy, warm starts, extras

In `campaign.py`: `STRATEGIES[KEY] = (100, 20, NEW)` and `VENDORS[KEY] = ("gadapt", "gadapt-X.Y.Z")`, so only this strategy runs with the
new release (`tune` switches the environment; the study names become `gadapt-0XY-<group>-20d-2000-<transform>-area`).

In `campaign_20d_2000.json`, an entry `KEY` with, per group (separable, nonseparable, rotated):

- `warm_starts`: the three validated configurations (`top1`-`top3`) of the group's latest GAdapt study, as trial parameters; the best
  trial that uses the operator the new options need (if it is not one of them); and that trial with the new options switched on, one
  variant per option and one with all (0.6.7: rate 0.05, the selection, both). The variants answer the question directly: the same
  configuration with and without the option.
- `extras`: the current `_20d` configuration, labelled `current <group>_20d (trial N, 2000/variable)`, so the validation re-runs it with the
  new release on the same seeds.

Write the entry with a short script that reads the validation JSONs and the study databases (`optuna.load_study`), not by hand.

## 5. Check before the run

```bash
<python> campaign.py python -m pytest -q
PYTHONPATH=vendor/gadapt-X.Y.Z:. <python> .claude/skills/test-new-gadapt-options/scripts/check_space.py NEW KEY --previous full7
<python> campaign.py tune KEY --dry-run
```

`check_space.py` (run it with the new release on the path: `campaign.py python` always uses the campaign's 0.6.4) checks that
`baseline_for(NEW)` has every parameter, that every warm start and extra passes the space's rule and runs a tiny GAdapt run, and that
random configurations of the space suggest exactly their active parameters, with the feasible ones that use a new option running too.

## 6. Run

```bash
<python> campaign.py tune KEY > results_20d_2000_KEY_runner.log 2>&1
```

In the background (`run_in_background`; on Windows the same command in PowerShell). The runner keeps the computer awake and resumes when
run again. About 1 h separable, 1.3 h non-separable, 45 min rotated, validations included (0.6.7, 14 cores). Early trials that score
+6.000 with "40 failed runs" in 0 s are infeasible configurations (e.g. no operator for a mutation rate): normal, as in every study.

## 7. Read the result

```bash
<python> .claude/skills/hpo-campaign/scripts/validation_summary.py "results/gadapt-0XY-*_validation.json"
<python> .claude/skills/test-new-gadapt-options/scripts/option_effect.py results/gadapt-0XY-<group>-20d-2000-<transform>-area --new-params p1,p2
```

`option_effect.py` prints the enqueued warm starts with their search scores (the with/without variants side by side), the best trials
with the values of the new parameters and how many of them use each, and the validated candidates with the same values. Report per group:

- the variants against their base trial (did switching the option on help that configuration?);
- how many of the best trials use each option;
- the validated winner against the current `_20d` re-run on the new release, and whether the winner uses the options at all.

Be careful with search scores: rotated studies use only 4 runs per function, and in 0.6.7 the selection looked better in the search
(5 of the 6 best rotated trials) but both validated configurations with it lost to the current one. Only the validation counts. A
winner that does not use the new options is still a result (a better configuration found by re-tuning), but say plainly that the options
did not help; that is also an answer for the research (a diversity-driven option that does not help is a negative result).

## Improvements to adopt next time (from the 0.6.7 study, not yet applied to the steps above)

1. **Ablation first, search only if needed.** The question is whether the options help, and a paired ablation answers it directly at
   about 10-20% of the search's cost. Take each group's top 3 and the best trial with the prerequisite operator, each with and without
   each option (2-3 values for a number), on validation seeds, with a paired Wilcoxon test per function. Run the 100-trial search only
   if an option helps somewhere or its value needs tuning. In 0.6.7 both applied gains came from configurations without the new options:
   that was re-tuning, so report it apart from "the option helps".
2. **Only validation counts, also for the variants.** The 0.6.7 conclusion "the target made it worse in every group" rested on search
   scores (4-8 runs per function). Put the with/without variants into `extras`, so they are compared on the validation seeds.
3. **Compare with gadapt's own benchmark, and diagnose a contradiction before recording a negative result.** In step 1, note under which
   conditions each option was measured in gadapt (population, number of mutated variables, metric: final gap or area, budget). The 0.6.7
   diversity target helped in gadapt's benchmark and hurt badly here. The cause, found with paired runs (gadapt CLAUDE.md, the
   `adaptive_step_min_success_rate` note):
   - The tuned configurations already solved the separable functions, so the area score could only reward speed, which a lower target costs.
   - They gave each variable about 785 width updates in a run, against 2,600 in gadapt's setup: too few for the slower shrinking.
   - The cost diversity falls to about 0 early, so the target sits at its minimum for most of the run.
4. **Report the denominator.** For each option, say how many of the trials had it active and on, not only how many of the best use it.
   An option behind a prerequisite flag may be sampled rarely.
5. **Detect behaviour changes before the long run.** In step 5, run each current `_20d` configuration with a few seeds on one function on
   both the old and the new vendored release and compare exactly. With the new options off, gadapt promises bit-identical results, so a
   difference means a behaviour change (as the 0.6.6 decay change), which is better known before the run than found in the extras.
6. **Send the result back to gadapt.** When an option is found worse in tuned configurations, add the conditions to gadapt's CLAUDE.md and,
   if the README presents the option as helpful, to the README (this was done for 0.6.7).

## 8. Apply and record

If a group's validated winner beats its current `_20d` configuration, ask the user whether to apply it, then follow the
apply-tuned-config skill. In the docstring say which release validated it and whether it needs an option newer than the gadapt of
`gadapt_experiments/requirements.txt` (if it does, that file must be raised too, which the user decides). Then update
`docs/CAMPAIGN_STATE.md` (the design table, the status table, a results section for the study) and the hpo-campaign skill (the new strategy
in its command list), and commit in this repository: the space, `campaign.py`, the JSON, the tests, `vendor/gadapt-X.Y.Z`, the study
databases and validation files (`.gitignore` already admits `results/*20d-2000*.db` and the validation JSONs). Push only when the user asks.
