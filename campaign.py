"""
Cross-platform runner (macOS, Windows, Linux) of the tuning campaign at 20 variables with 2,000 evaluations per variable. It does what
run_20d_2000_campaign.sh and run_20d_2000_diversity.sh do, with the same study names, logs and .done files, so either can resume the
other's work. Run it with the Python of the project's virtual environment (macOS/Linux: .venv/bin/python, Windows: .venv\\Scripts\\python):

    python campaign.py tune STRATEGY [STRATEGY ...] [--scoring area|target] [--blend]
        One algorithm after the other (gadapt, pygad_random, pygad_adaptive, cmaes, scipy_de), each on the three groups of functions
        (separable, non-separable, rotated): a study, then the validation of its top 3. --blend (PyGAD only): the search space with the
        experiments' blend crossover too (studies ...-blend-SCORING, warm starts "warm_starts_blend" of campaign_20d_2000.json).
        --dimensions N (default 20): the number of variables; the studies are named ...-Nd-2000-..., the logs results_Nd_2000_...,
        and the warm starts and extras come from campaign_Nd_2000.json. --groups separable nonseparable rotated: only these groups.
    python campaign.py diversity [SPACE ...]
        The GAdapt diversity studies (default: all the spaces of DEFAULT_SPACES, in that order).
    python campaign.py hpo ARGS...
        python -m gadapt_hpo ARGS with the environment of the campaign (the vendored gadapt 0.6.4 first on the path), e.g.
        "python campaign.py hpo report --study-name gadapt-separable-20d-2000-shifted-area".
    python campaign.py python SCRIPT ARGS...
        Run a Python script (e.g. analysis/ablation/run_div.py) with that environment.

Common options: --after FILE (wait until FILE exists before starting: a queue behind another runner), --no-keep-awake (by default the
computer is kept from sleeping while it runs: caffeinate on macOS, SetThreadExecutionState on Windows), --dry-run (print the commands).

Run the same command again to resume: a step whose validation file exists is skipped, and a study continues with its remaining trials
(trials left RUNNING by an interruption are marked FAIL first). A step whose log stays unchanged for 60 minutes is killed and restarted
(at most 3 attempts). Stop it with Ctrl-C: the running gadapt_hpo process and its workers are stopped too.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENDOR = ROOT / "vendor" / "gadapt-0.6.4"  # the release of the campaign; a strategy of VENDORS runs with another one
DIMS = 20  # the number of variables of the campaign (tune --dimensions)
SEPARABLE = ["sphere", "rastrigin", "styblinski_tang", "high_conditioned_elliptic", "levy"]
NONSEPARABLE = ["rosenbrock", "ackley", "griewank", "schwefel_1_2", "expanded_schaffer_f6"]
# group, label in the study name, functions, transform, runs per function and trial
GROUPS = [("separable", "separable", SEPARABLE, "shifted", 8),
          ("nonseparable", "nonseparable", NONSEPARABLE, "shifted", 8),
          ("rotated", "all", SEPARABLE + NONSEPARABLE, "shifted_rotated", 4)]
# The rotated functions of BBOB (COCO; gadapt_hpo/benchmarks/bbob.py). Not one of the campaign's three groups: only for the strategies of
# GROUPS_OF that name it. The functions bring their own shifts and rotations (transform "none")
BBOB_GROUP = ("bbob_rotated", "rotated", [f"bbob_f{i}" for i in (6, 7, *range(9, 20), *range(21, 25))], "none", 4)
# group -> instances (default 4). BBOB: the 4 (8) runs of a trial use the instances 101-104 (101-108), the 10 runs of a validation 101-110
INSTANCES = {"bbob_rotated": 10}
# strategy -> trials, random start trials, search space
STRATEGIES = {"gadapt": (250, 40, "full6"), "pygad_random": (200, 30, "native"), "pygad_adaptive": (200, 30, "native"),
              "cmaes": (100, 20, "standard"), "scipy_de": (150, 30, "standard"),
              # GAdapt 0.6.7: the full7 space (full6 + the two new adaptive_step options), a shorter study warm-started from the
              # 2000/variable full6 winners (campaign JSON "gadapt_067")
              "gadapt_067": (100, 20, "full7"),
              # GAdapt 0.6.10, rotated only: the full8 space (full7 + the learned coordinates, the arithmetic crossover and the
              # adaptive_step rate), warm-started from the full7 winners (campaign JSON "gadapt_0610")
              "gadapt_0610": (100, 20, "full8"),
              # GAdapt, separable only, without adaptive_step, with diversity rules required in the decision variable mutation and
              # the population mutation rate and parent_diversity in the selection (the dvdiv-pd space); a deeper search
              "gadapt_dvdiv": (400, 40, "dvdiv-pd"),
              # GAdapt without adaptive_step, at least one diversity rule (the 2-variable campaign)
              "gadapt_noas": (250, 40, "full6-noas"),
              # GAdapt with adaptive_step and cost_diversity together in the mutation of the decision variables (non-separable only)
              "gadapt_pair": (200, 30, "full7-pair"),
              # GAdapt 0.6.11: the full7-0611 space (full7 with number_of_mutation_candidate_solutions instead of the percentage and the
              # lookback or the cost decades of the population mutation rate), warm-started from the current winners and the same with
              # the new options on (campaign JSON "gadapt_0611")
              "gadapt_0611": (150, 25, "full7-0611"),
              # GAdapt 0.6.12: full7-0611 with the same_parents selection (required) and its tolerance, warm-started from the current winners
              "gadapt_0612": (150, 25, "full7-0612"),
              # GAdapt 0.6.13, non-separable and rotated: the full8-0613 space (directional diversity always on), from the beginning
              "gadapt_0613": (200, 60, "full8-0613"),
              # GAdapt on the rotated BBOB functions
              "gadapt_bbob": (250, 40, "full6"),
              # the same with adaptive_step required in the rate, the selection and the mutator of the decision variables (gadapt 0.6.9)
              "gadapt_bbob_as3": (250, 40, "as3")}
# strategy -> (the strategy of gadapt_hpo, the vendored gadapt it runs with)
VENDORS = {"gadapt_067": ("gadapt", "gadapt-0.6.7"), "gadapt_0610": ("gadapt", "gadapt-0.6.10"),
           "gadapt_dvdiv": ("gadapt", "gadapt-0.6.7"), "gadapt_noas": ("gadapt", "gadapt-0.6.7"), "gadapt_pair": ("gadapt", "gadapt-0.6.7"), "gadapt_0611": ("gadapt", "gadapt-0.6.11"), "gadapt_0612": ("gadapt", "gadapt-0.6.12"),
           "gadapt_0613": ("gadapt", "gadapt-0.6.13"),
           "gadapt_bbob": ("gadapt", "gadapt-0.6.7"), "gadapt_bbob_as3": ("gadapt", "gadapt-0.6.9")}
# strategy -> the groups it tunes (default: all three) and how many of its best trials are validated (default 3)
GROUPS_OF = {"gadapt_0613": ("nonseparable", "rotated"), "gadapt_dvdiv": ("separable",), "gadapt_pair": ("nonseparable",), "gadapt_0610": ("rotated",), "gadapt_bbob": ("bbob_rotated",),
             "gadapt_bbob_as3": ("bbob_rotated",)}
VALIDATE_TOP = {"gadapt_dvdiv": 5, "gadapt_bbob": 5, "gadapt_bbob_as3": 5}
# strategy -> runs per function and trial, when not the ones of its group (4 were noisy on BBOB, above all f21)
RUNS_OF = {"gadapt_bbob_as3": 8}
# number of variables -> (runs per function and trial x, trials and random start trials x, validation runs, validated top trials), for a
# deeper campaign; none now (the 2-variable campaign uses the 20-variable depth: the user's choice of 21.12.2026)
DEPTH: dict[int, tuple[int, int, int, int]] = {}
DIVERSITY_TRIALS, DIVERSITY_STARTUP = 120, 25
DEFAULT_SPACES = ["div-none+as", "div-only-pmr_cost+as", "div-only-pmr_columnar+as", "div-only-parent_selection+as",
                  "div-only-csr_columnar+as", "div-only-columnar_selection+as", "div-only-dv_columnar", "div-only-dv_cost", "div-all",
                  "div-none"]
STALL_SECONDS, POLL_SECONDS, ATTEMPTS = 60 * 60, 20, 3
IS_WINDOWS = os.name == "nt"

os.chdir(ROOT)


def environment(vendor: Path) -> dict[str, str]:
    return {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONWARNINGS": "ignore",
            "PYTHONPATH": os.pathsep.join([str(vendor), str(ROOT)] + ([os.environ["PYTHONPATH"]] if os.environ.get("PYTHONPATH") else []))}


ENV = environment(VENDOR)
sys.path[:0] = [str(VENDOR), str(ROOT)]
DRY_RUN = False
_child: subprocess.Popen | None = None


def say(text: str) -> None:
    print(f"{datetime.now():%d.%m %H:%M} {text}", flush=True)


def budget(scoring: str, instances: int = 4) -> list[str]:
    return ["--evaluations-per-variable", "2000", "--dimensions", str(DIMS), "--instances", str(instances), "--scoring", scoring]


def remaining(study: str, target: int) -> int:
    """The trials still to run; trials left RUNNING by an interruption are marked FAIL (they would never finish)."""
    import optuna
    optuna.logging.set_verbosity(optuna.logging.ERROR)
    if not (ROOT / "results" / f"{study}.db").exists():  # not started yet (do not create an empty database)
        return target
    try:
        s = optuna.load_study(study_name=study, storage=f"sqlite:///results/{study}.db")
    except Exception:
        return target
    for t in s.get_trials(deepcopy=False, states=(optuna.trial.TrialState.RUNNING,)):
        s._storage.set_trial_state_values(t._trial_id, state=optuna.trial.TrialState.FAIL)
    return max(0, target - len(s.get_trials(deepcopy=False, states=(optuna.trial.TrialState.COMPLETE,))))


def _kill_tree(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    if IS_WINDOWS:
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True)
    else:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    proc.wait()


def _start(command: list[str], log: Path) -> subprocess.Popen:
    global _child
    out = open(log, "ab")
    kwargs = {} if IS_WINDOWS else {"start_new_session": True}  # its own process group, so that the workers can be killed with it
    _child = subprocess.Popen(command, stdout=out, stderr=subprocess.STDOUT, env=ENV, **kwargs)
    out.close()
    return _child


def guarded(log: str, study: str, target: int, args: list[str], stall_seconds: int = STALL_SECONDS,
            poll_seconds: int = POLL_SECONDS, command: list[str] | None = None) -> bool:
    """Run gadapt_hpo ARGS (an optimize step if TARGET > 0, else a validation), restarting it if its log stays quiet too long."""
    log_path = ROOT / log
    for attempt in range(1, ATTEMPTS + 1):
        cmd = command or [sys.executable, "-u", "-m", "gadapt_hpo", *args]
        if target > 0 and command is None:
            left = remaining(study, target)
            if left == 0:
                return True
            cmd = cmd + ["--trials", str(left)]
        if DRY_RUN:
            print("  " + subprocess.list2cmdline(cmd), f">> {log}")
            return True
        proc = _start(cmd, log_path)
        size, quiet_since = -1, time.monotonic()
        while proc.poll() is None:
            time.sleep(poll_seconds)
            now = log_path.stat().st_size if log_path.exists() else 0
            if now != size:
                size, quiet_since = now, time.monotonic()
            elif time.monotonic() - quiet_since >= stall_seconds and proc.poll() is None:
                with open(log_path, "a") as f:
                    f.write(f"STALLED (attempt {attempt}), restarting\n")
                _kill_tree(proc)
        if proc.returncode == 0:
            return True
        with open(log_path, "a") as f:
            f.write(f"FAILED (attempt {attempt})\n")
    return False


def _study_entry(strategy: str, group: str) -> dict:
    return json.loads((ROOT / f"campaign_{DIMS}d_2000.json").read_text())[strategy][group]


def step(study: str, optimize_args: list[str], trials: int, validate_args: list[str], top: int = 3, validation_runs: int = 10) -> None:
    if (ROOT / "results" / f"{study}_validation.json").exists():
        say(f"already done: {study}")
        return
    if not guarded(f"results_{DIMS}d_2000_{study}.log", study, trials, ["optimize", "--study-name", study, *optimize_args]):
        sys.exit(f"study failed: {study}")
    if not guarded(f"results_{DIMS}d_2000_{study}_validate.log", study, 0,
                   ["validate", "--study-name", study, "--top", str(top), "--validation-runs", str(validation_runs), *validate_args]):
        sys.exit(f"validation failed: {study}")
    if not DRY_RUN:
        say(f"finished {study}")


def tune(strategy: str, scoring: str, blend: bool, groups: list[str] | None = None) -> None:
    global ENV
    trials, startup, space = STRATEGIES[strategy]
    runs_x, trials_x, validation_runs, top = DEPTH.get(DIMS, (1, 1, 10, VALIDATE_TOP.get(strategy, 3)))
    trials, startup = trials * trials_x, startup * trials_x
    hpo_strategy, vendor = VENDORS.get(strategy, (strategy, VENDOR.name))
    ENV = environment(ROOT / "vendor" / vendor)
    variant, warm_key = "", "warm_starts"
    if blend:
        if not strategy.startswith("pygad_"):
            sys.exit("--blend is for pygad_random and pygad_adaptive only")
        space, variant, warm_key = "standard", "-blend", "warm_starts_blend"
    for group, label, functions, transform, runs in [*GROUPS, BBOB_GROUP]:
        if group not in GROUPS_OF.get(strategy, tuple(g[0] for g in GROUPS)) or (groups and group not in groups):
            continue
        runs = RUNS_OF.get(strategy, runs)
        study = f"{strategy.replace('_', '-')}-{label}-{DIMS}d-2000-{transform.replace('_', '-')}{variant}-{scoring}"
        entry = _study_entry(strategy, group)
        enqueue = [a for c in entry[warm_key] for a in ("--enqueue", json.dumps(c))]
        extras = [a for k, v in entry["extras"].items() for a in ("--extra", f"{k}={json.dumps(v)}")]
        step(study, ["--strategy", hpo_strategy, "--search-space", space, *budget(scoring, INSTANCES.get(group, 4)), "--functions", *functions,
                     "--function-transform", transform, "--runs-per-problem", str(runs * runs_x), "--startup-trials", str(startup), *enqueue],
             trials, extras, top, validation_runs)
    suffix = "_area" if scoring == "area" else ""
    if not DRY_RUN:
        part = "" if not groups else "_" + "_".join(groups)
        (ROOT / f"results_{DIMS}d_2000_{strategy}{variant.replace('-', '_')}{suffix}{part}.done").write_text("done\n")


def diversity(spaces: list[str]) -> None:
    from gadapt_hpo.search_space import DIVERSITY_SPACES
    unknown = [s for s in spaces if s not in DIVERSITY_SPACES]
    if unknown:
        sys.exit(f"unknown diversity space: {', '.join(unknown)} (known: {', '.join(sorted(DIVERSITY_SPACES))})")
    for space in spaces:
        for group, label, functions, transform, runs in GROUPS:
            study = f"gadapt-{space.replace('_', '-')}-{label}-20d-2000-{transform.replace('_', '-')}-area".replace("+", "-")
            step(study, ["--strategy", "gadapt", "--search-space", space, *budget("area"), "--functions", *functions,
                         "--function-transform", transform, "--runs-per-problem", str(runs), "--startup-trials", str(DIVERSITY_STARTUP)],
                 DIVERSITY_TRIALS, [])
        if not DRY_RUN:
            (ROOT / f"results_20d_2000_diversity_{space}.done").write_text("done\n")
    if not DRY_RUN:
        (ROOT / "results_20d_2000_diversity.done").write_text("done\n")


def keep_awake() -> None:
    """Keep the computer from sleeping while this process runs (the display may still turn off)."""
    if sys.platform == "darwin" and shutil.which("caffeinate"):
        subprocess.Popen(["caffeinate", "-is", "-w", str(os.getpid())])
    elif IS_WINDOWS:
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
    elif shutil.which("systemd-inhibit"):
        say("tip: on Linux run it under 'systemd-inhibit --what=sleep' to keep the computer awake")


def _stop(signum, frame):  # Ctrl-C, or the runner itself being stopped: stop the running step and its workers with it
    if _child is not None:
        _kill_tree(_child)
    say("stopped; run the same command again to resume")
    sys.exit(130)


def main(argv: list[str] | None = None) -> int:
    global DRY_RUN
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] in ("hpo", "python"):  # passed on as they are (argparse would take their options for its own)
        rest = argv[1:]
        cmd = [sys.executable, "-m", "gadapt_hpo", *rest] if argv[0] == "hpo" else [sys.executable, *rest]
        return subprocess.call(cmd, env=ENV)
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--after", help="wait until this file exists (e.g. another runner's .done file) before starting")
    common.add_argument("--no-keep-awake", action="store_true", help="let the computer sleep")
    common.add_argument("--dry-run", action="store_true", help="print the commands instead of running them")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("tune", parents=[common], help="tune one or more algorithms on the three groups")
    p.add_argument("strategies", nargs="+", choices=sorted(STRATEGIES))
    p.add_argument("--scoring", choices=["area", "target"], default="area")
    p.add_argument("--blend", action="store_true", help="PyGAD: allow the experiments' blend crossover")
    p.add_argument("--dimensions", type=int, default=20, help="number of variables (default 20); campaign_<N>d_2000.json")
    p.add_argument("--groups", nargs="+", choices=["separable", "nonseparable", "rotated"], help="only these groups")
    p = sub.add_parser("diversity", parents=[common], help="the GAdapt diversity studies")
    p.add_argument("spaces", nargs="*", default=DEFAULT_SPACES)
    p = sub.add_parser("hpo", help="python -m gadapt_hpo ARGS with the campaign's environment")
    p.add_argument("args", nargs=argparse.REMAINDER)
    p = sub.add_parser("python", help="run a Python script with the campaign's environment")
    p.add_argument("args", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)

    global DIMS
    DRY_RUN = args.dry_run
    DIMS = getattr(args, "dimensions", 20)
    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)
    if not DRY_RUN and not args.no_keep_awake:
        keep_awake()
    if args.after:
        say(f"waiting for {args.after}")
        while not (ROOT / args.after).exists():
            time.sleep(60)
    if args.command == "tune":
        for strategy in args.strategies:
            tune(strategy, args.scoring, args.blend, args.groups)
    else:
        diversity(args.spaces)
    return 0


if __name__ == "__main__":
    sys.exit(main())
