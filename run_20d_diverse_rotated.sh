#!/bin/bash
# GAdapt retuned for the rotated group (all ten functions, shifted and rotated) at 20 variables, 10,000 evaluations per variable, in the
# full6 search space: every configuration uses at least one diversity mutation rule, adaptive_step is used on its own, and only the
# parameters that matter are suggested (see search_space.py). The same design as the GAdapt step of run_20d_campaign.sh all
# (250 trials, 40 startup, 4 runs per function, fixed-target scoring), then validation of the top 3 with 10 runs per function against
# the configuration it would replace (rotated_functions_20d, trial 219 of gadapt-all-20d-shifted-rotated-target, no diversity mutation)
# and the experiments' rotated_functions.
# Warm start: the best trials of that study that already keep the full6 rules (168, 176, 245, 202), from campaign_20d_diverse_rotated.json.
# Run it again to resume: finished steps are skipped, the study continues with its remaining trials.
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=vendor/gadapt-0.6.4:. PYTHONWARNINGS=ignore
PY=.venv/bin/python
STUDY=gadapt-all-20d-shifted-rotated-target-diverse
LOG=results_20d_${STUDY}.log
FUNCTIONS="sphere rastrigin styblinski_tang high_conditioned_elliptic levy rosenbrock ackley griewank schwefel_1_2 expanded_schaffer_f6"
TRIALS=250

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

# guarded LOG TARGET -- command...   (TARGET: trials of an optimize step, 0 for validation); a step whose log is quiet for 60 minutes
# awake is killed and resumed
guarded() {
    log=$1; target=$2; shift 3
    for attempt in 1 2 3; do
        if [ "$target" -gt 0 ]; then
            left=$(remaining "$STUDY" "$target")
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

if [ -f results/${STUDY}_validation.json ]; then echo "already done: $STUDY"; exit 0; fi
enqueue=()
while IFS= read -r line; do enqueue+=(--enqueue "$line"); done < <($PY -c "
import json; [print(json.dumps(c)) for c in json.load(open('campaign_20d_diverse_rotated.json'))['warm_starts']]")
guarded $LOG $TRIALS -- optimize --study-name $STUDY --strategy gadapt --search-space full6 --evaluations-per-variable 10000 \
    --dimensions 20 --instances 4 --scoring target --functions $FUNCTIONS --function-transform shifted_rotated --runs-per-problem 4 \
    --startup-trials 40 "${enqueue[@]}" || { echo "study failed: $STUDY"; exit 1; }
extra=()
while IFS= read -r line; do extra+=(--extra "$line"); done < <($PY -c "
import json; [print(f'{k}={json.dumps(v)}') for k, v in json.load(open('campaign_20d_diverse_rotated.json'))['extras'].items()]")
guarded results_20d_${STUDY}_validate.log 0 -- validate --study-name $STUDY --top 3 --validation-runs 10 "${extra[@]}" \
    || { echo "validation failed: $STUDY"; exit 1; }
echo "$(date '+%d.%m %H:%M') finished $STUDY"
echo done > results_20d_diverse_rotated.done
