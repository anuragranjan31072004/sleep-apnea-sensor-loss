#!/bin/sh
# All analyses that need only the stored estimates (no recordings). About five minutes on one core. usage: sh run_analyses.sh [python]
PY=${1:-python3}; export OMP_NUM_THREADS=1; mkdir -p logs
run(){ n=$1; shift; if $PY "$@" > logs/$n.txt 2>&1; then echo "ok   $n"; else echo "FAIL $n (see logs/$n.txt)"; fi; }
S=proj/src
run eval3 $S/eval3.py 1-2; run robust $S/robust.py; run decide $S/decide.py; run intervals $S/sir_int.py; run rules $S/sir_rules.py; run cost $S/sir_cost.py
run theory $S/theory.py; run shapley $S/shapley.py sensors 1-2; run uncert $S/uncert.py; run misc $S/misc.py; run cluster $S/cluster_robust.py
run sites $S/eval3_sites.py 1-2; run athens $S/sir_shift.py athens proj/results/v5/athens_main_ids.txt; run athens_pair $S/ath_pair.py; run ath_match $S/ath_match.py
run faults $S/faults_eval.py; run safeguard $S/safeguard.py; run stricter_ext $S/robust_ext.py; run patient_cal $S/patient_cal.py; run scorers $S/scorers.py; run scorers_lopo $S/scorers_lopo.py
(cd frozen_run && mkdir -p logs && run robust $S/robust.py && run athens $S/sir_shift.py athens proj/results/v5/athens_main_ids.txt)
$PY verify.py
