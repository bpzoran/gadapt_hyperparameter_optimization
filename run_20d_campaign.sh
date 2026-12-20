#!/bin/bash
# Tuning of SciPy DE, CMA-ES, PyGAD (random mutation), PyGAD (adaptive mutation) and GAdapt at 20 variables with the CEC budget of
# 10,000 evaluations per variable (200,000 per run), one group of functions per call:
#   ./run_20d_campaign.sh separable      (shifted separable functions)
#   ./run_20d_campaign.sh nonseparable   (shifted non-separable functions)
#   ./run_20d_campaign.sh all            (all ten functions, shifted and rotated)
# Per group: DE (150 trials), CMA-ES (100), PyGAD random (200), PyGAD adaptive (200), GAdapt (full5 space, 250), each followed by its
# validation.
# Fixed-target scoring (--scoring target): a run that reaches the gap 1e-8 scores by the fraction of the budget it needed, so the
# configurations that solve a problem are still ranked (with the plain gap score most separable configurations tied at -8). The studies
# made with the gap score before (*-separable-20d-shifted, without -target) are kept.
# GAdapt is the frozen copy of the library at 0.6.4 in vendor/ (the venv has an older release).
# Run it again to resume: finished steps are skipped, a study continues with its remaining trials. A step whose log gets nothing for
# 60 minutes awake is killed and resumed. Remove nothing in results/ while it runs.
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=vendor/gadapt-0.6.4:. PYTHONWARNINGS=ignore
PY=.venv/bin/python
BUDGET="--evaluations-per-variable 10000 --dimensions 20 --instances 4 --scoring target"
SEPARABLE="sphere rastrigin styblinski_tang high_conditioned_elliptic levy"
NONSEPARABLE="rosenbrock ackley griewank schwefel_1_2 expanded_schaffer_f6"
ALL="$SEPARABLE $NONSEPARABLE"

# completed trials still to run (trials left running by a killed process are marked failed first)
remaining() {
    $PY - "$1" "$2" <<'E'
import sys, optuna
optuna.logging.set_verbosity(optuna.logging.ERROR)
name, target = sys.argv[1], int(sys.argv[2])
try:
    study = optuna.load_study(study_name=name, storage=f"sqlite:///results/{name}.db")
except Exception:
    print(target); sys.exit()
for t in study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.RUNNING,)):
    study._storage.set_trial_state_values(t._trial_id, state=optuna.trial.TrialState.FAIL)
print(max(0, target - len(study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.COMPLETE,)))))
E
}

# guarded LOG STUDY TARGET -- command...   (TARGET is the number of trials for an optimize step, 0 for other steps)
guarded() {
    log=$1; study=$2; target=$3; shift 4
    for attempt in 1 2 3; do
        if [ "$target" -gt 0 ]; then
            left=$(remaining "$study" "$target")
            [ "$left" -eq 0 ] && return 0
            $PY -u -m gadapt_hpo "$@" --trials "$left" >> "$log" 2>&1 &
        else
            $PY -u -m gadapt_hpo "$@" >> "$log" 2>&1 &
        fi
        pid=$!
        quiet=0; size=-1
        while kill -0 $pid 2>/dev/null; do
            sleep 20
            now=$(wc -c < "$log" | tr -d " ")
            if [ "$now" = "$size" ]; then quiet=$((quiet + 1)); else quiet=0; size=$now; fi
            if [ $quiet -ge 180 ] && kill -0 $pid 2>/dev/null; then
                echo "STALLED (attempt $attempt), restarting" >> "$log"
                pkill -9 -P $pid; kill -9 $pid
            fi
        done
        wait $pid && return 0
        echo "FAILED (attempt $attempt)" >> "$log"
    done
    return 1
}

# step STRATEGY GROUP TRIALS STARTUP FUNCTIONS TRANSFORM RUNS EXTRA...
step() {
    strategy=$1; group=$2; trials=$3; startup=$4; functions=$5; transform=$6; runs=$7; shift 7
    prefix=${strategy//_/-}
    study=$prefix-$group-20d-$transform-target
    study=${study//_/-}
    log=results_20d_${study}.log
    if [ -f results/${study}_validation.json ]; then echo "$(date '+%d.%m %H:%M') already done: $study"; return 0; fi
    space=""; [ "$strategy" = gadapt ] && space="--search-space full5"
    enqueue=()
    while IFS= read -r line; do enqueue+=(--enqueue "$line"); done < <($PY -c "
import json; [print(json.dumps(c)) for c in json.load(open('campaign_20d_warm_starts.json'))['$strategy']['${group/all/rotated}']]")
    guarded $log $study $trials -- optimize --study-name $study --strategy $strategy $space $BUDGET --functions $functions \
        --function-transform $transform --runs-per-problem $runs --startup-trials $startup "${enqueue[@]}" \
        || { echo "study failed: $study"; exit 1; }
    extra=()
    names=("library default" "50-D winner"); case $strategy in gadapt|pygad_*) names=("experiments config") ;; esac
    i=0
    while IFS= read -r line; do extra+=(--extra "${names[$i]}=$line"); i=$((i + 1)); done < <($PY -c "
import json; [print(json.dumps(c)) for c in json.load(open('campaign_20d_warm_starts.json'))['$strategy']['${group/all/rotated}']]")
    guarded results_20d_${study}_validate.log $study 0 -- validate --study-name $study --top 3 --validation-runs 10 "${extra[@]}" \
        || { echo "validation failed: $study"; exit 1; }
    echo "$(date '+%d.%m %H:%M') finished $study"
}

group=$1
case $group in
    separable) functions=$SEPARABLE; transform=shifted; runs=8 ;;
    nonseparable) functions=$NONSEPARABLE; transform=shifted; runs=8 ;;
    all) functions=$ALL; transform=shifted_rotated; runs=4 ;;
    *) echo "usage: $0 separable|nonseparable|all"; exit 2 ;;
esac
step scipy_de $group 150 30 "$functions" $transform $runs
step cmaes $group 100 20 "$functions" $transform $runs
step pygad_random $group 200 30 "$functions" $transform $runs
step pygad_adaptive $group 200 30 "$functions" $transform $runs
step gadapt $group 250 40 "$functions" $transform $runs
echo done > results_20d_$group.done
