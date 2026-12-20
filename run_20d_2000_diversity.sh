#!/bin/bash
# What each diversity mutation rule of GAdapt contributes: one study per diversity space (gadapt_hpo/search_space.py), each tuning every
# other parameter, at 20 variables with 2,000 evaluations per variable and the area scoring, on all three groups of functions:
#   ./run_20d_2000_diversity.sh [SPACE...]      (default: all the spaces of DEFAULT_SPACES, in that order)
#   div-none[+as]            the control: no diversity rule
#   div-only-RULE[+as]       only that rule (pmr_cost, pmr_columnar, parent_selection, csr_columnar, columnar_selection, dv_columnar, dv_cost)
#   div-all                  every diversity mutation rule
# The suffix +as also tunes adaptive_step (a step size learned from the success of the offspring, not a diversity rule) as an alternative
# of the non-diversity mutation of the decision variables; the rules of the decision variables cannot have it (it is used on its own).
# The crossover probability is fixed in all of them. Groups and runs as in run_20d_2000_campaign.sh: separable (shifted, 8 runs per
# function), nonseparable (shifted, 8 runs) and rotated (all ten, shifted and rotated, 4 runs). 120 trials (25 startup), no warm starts
# (every space starts the same way), validation of the top 3 with 10 runs per function. The winners of all the spaces and the tuned
# PyGAD random configurations are compared afterwards on fresh seeds.
# Run it again to resume: finished steps are skipped, a study continues with its remaining trials.
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=vendor/gadapt-0.6.4:. PYTHONWARNINGS=ignore
PY=.venv/bin/python
BUDGET="--evaluations-per-variable 2000 --dimensions 20 --instances 4 --scoring area"
SEPARABLE="sphere rastrigin styblinski_tang high_conditioned_elliptic levy"
NONSEPARABLE="rosenbrock ackley griewank schwefel_1_2 expanded_schaffer_f6"
TRIALS=120
STARTUP=25
DEFAULT_SPACES="div-none+as div-only-pmr_cost+as div-only-pmr_columnar+as div-only-parent_selection+as div-only-csr_columnar+as
 div-only-columnar_selection+as div-only-dv_columnar div-only-dv_cost div-all div-none"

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

# guarded LOG STUDY TARGET -- command...   (TARGET: trials of an optimize step, 0 for validation); a step whose log is quiet for 60
# minutes awake is killed and resumed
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

# step SPACE GROUP FUNCTIONS TRANSFORM RUNS
step() {
    space=$1; group=$2; functions=$3; transform=$4; runs=$5
    label=$group; [ "$group" = rotated ] && label=all
    study=gadapt-${space//_/-}-$label-20d-2000-${transform//_/-}-area
    study=${study//+/-}
    log=results_20d_2000_${study}.log
    if [ -f results/${study}_validation.json ]; then echo "$(date '+%d.%m %H:%M') already done: $study"; return 0; fi
    guarded $log $study $TRIALS -- optimize --study-name $study --strategy gadapt --search-space $space $BUDGET \
        --functions $functions --function-transform $transform --runs-per-problem $runs --startup-trials $STARTUP \
        || { echo "study failed: $study"; exit 1; }
    guarded results_20d_2000_${study}_validate.log $study 0 -- validate --study-name $study --top 3 --validation-runs 10 \
        || { echo "validation failed: $study"; exit 1; }
    echo "$(date '+%d.%m %H:%M') finished $study"
}

spaces=${*:-$DEFAULT_SPACES}
for space in $spaces; do
    $PY -c "import sys; from gadapt_hpo.search_space import DIVERSITY_SPACES as d; sys.exit(0 if '$space' in d else 1)" \
        || { echo "unknown diversity space: $space"; exit 2; }
done
for space in $spaces; do
    step $space separable "$SEPARABLE" shifted 8
    step $space nonseparable "$NONSEPARABLE" shifted 8
    step $space rotated "$SEPARABLE $NONSEPARABLE" shifted_rotated 4
    echo done > results_20d_2000_diversity_${space}.done
done
echo done > results_20d_2000_diversity.done
