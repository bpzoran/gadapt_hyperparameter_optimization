#!/bin/bash
# Tuning at 20 variables with 2,000 evaluations per variable (40,000 per run), one algorithm per call, all three groups of functions:
#   ./run_20d_2000_campaign.sh gadapt|pygad_random|pygad_adaptive|cmaes|scipy_de [target|area] [blend]
# The second argument is the scoring (default target): area ranks the runs that reach 1e-8 by the area under their convergence curve
# instead of by the time to 1e-8 (see gadapt_hpo/evaluation.py); its studies end in -area instead of -target.
# Groups: separable (shifted, 8 runs per function), nonseparable (shifted, 8 runs) and rotated (all ten, shifted and rotated, 4 runs).
# The same design as run_20d_campaign.sh (fixed-target scoring, 4 instances; trials: DE 150 (30 startup), CMA-ES 100 (20), PyGAD 200 (30),
# GAdapt 250 (40); validation of the top 3 with 10 runs per function), with these search spaces:
#   gadapt   full6: at least one diversity mutation rule, adaptive_step on its own, only the parameters that matter
#   pygad_*  native: only the crossovers of PyGAD itself (the roulette wheel selection of the experiments is allowed); with the third
#            argument blend, standard: the blend crossover of the experiments too (studies ...-blend-SCORING, warm starts from the
#            validated top 3 of the 10,000-per-variable studies, warm_starts_blend in campaign_20d_2000.json)
# Warm starts: the validated top 3 of the 10,000-per-variable studies that keep these rules (filled with their best trials), and validated
# against the current *_20d configurations (tuned for 10,000 per variable) and the earlier extras, all from campaign_20d_2000.json.
# Run it again to resume: finished steps are skipped, a study continues with its remaining trials.
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=vendor/gadapt-0.6.4:. PYTHONWARNINGS=ignore
PY=.venv/bin/python
scoring=${2:-target}
case $scoring in target|area) ;; *) echo "scoring must be target or area"; exit 2 ;; esac
BUDGET="--evaluations-per-variable 2000 --dimensions 20 --instances 4 --scoring $scoring"
SEPARABLE="sphere rastrigin styblinski_tang high_conditioned_elliptic levy"
NONSEPARABLE="rosenbrock ackley griewank schwefel_1_2 expanded_schaffer_f6"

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

# step GROUP FUNCTIONS TRANSFORM RUNS
step() {
    group=$1; functions=$2; transform=$3; runs=$4
    label=$group; [ "$group" = rotated ] && label=all
    study=${strategy//_/-}-$label-20d-2000-${transform//_/-}$variant-$scoring
    log=results_20d_2000_${study}.log
    if [ -f results/${study}_validation.json ]; then echo "$(date '+%d.%m %H:%M') already done: $study"; return 0; fi
    enqueue=()
    while IFS= read -r line; do enqueue+=(--enqueue "$line"); done < <($PY -c "
import json; [print(json.dumps(c)) for c in json.load(open('campaign_20d_2000.json'))['$strategy']['$group']['$warm_key']]")
    guarded $log $study $trials -- optimize --study-name $study --strategy $strategy --search-space $space $BUDGET \
        --functions $functions --function-transform $transform --runs-per-problem $runs --startup-trials $startup "${enqueue[@]}" \
        || { echo "study failed: $study"; exit 1; }
    extra=()
    while IFS= read -r line; do extra+=(--extra "$line"); done < <($PY -c "
import json; [print(f'{k}={json.dumps(v)}') for k, v in json.load(open('campaign_20d_2000.json'))['$strategy']['$group']['extras'].items()]")
    guarded results_20d_2000_${study}_validate.log $study 0 -- validate --study-name $study --top 3 --validation-runs 10 "${extra[@]}" \
        || { echo "validation failed: $study"; exit 1; }
    echo "$(date '+%d.%m %H:%M') finished $study"
}

strategy=$1
case $strategy in
    gadapt) trials=250; startup=40; space=full6 ;;
    pygad_random|pygad_adaptive) trials=200; startup=30; space=native ;;
    cmaes) trials=100; startup=20; space=standard ;;
    scipy_de) trials=150; startup=30; space=standard ;;
    *) echo "usage: $0 gadapt|pygad_random|pygad_adaptive|cmaes|scipy_de [target|area] [blend]"; exit 2 ;;
esac
variant=""; warm_key=warm_starts
if [ "${3:-}" = blend ]; then
    case $strategy in pygad_random|pygad_adaptive) ;; *) echo "blend is for pygad_random and pygad_adaptive only"; exit 2 ;; esac
    space=standard; variant=-blend; warm_key=warm_starts_blend
fi
step separable "$SEPARABLE" shifted 8
step nonseparable "$NONSEPARABLE" shifted 8
step rotated "$SEPARABLE $NONSEPARABLE" shifted_rotated 4
suffix=""; [ "$scoring" = area ] && suffix=_area
echo done > results_20d_2000_$strategy${variant//-/_}$suffix.done
