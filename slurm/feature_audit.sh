#!/bin/bash
# Feature audit on all training rows (DECISIONS.md D9, D10): one Slurm array task per controlled variant
# of configs/hgb_full_all_rows.yaml. Each task logs one row to results/experiments.csv and saves
# its out-of-fold predictions to results/oof/audit_<name>.npz; notebooks/07_feature_study.ipynb
# compares them as paired differences against audit_full.
#
#   sbatch slurm/feature_audit.sh          (from the repo root, with .venv set up)
#
# The lab's ws-ia QOS allows 2 running jobs, 24 cores and 110 GB per user, hence 2 tasks x 12 cores x 53 GB.
#
#SBATCH --job-name=feature-audit
#SBATCH --partition=ws-ia
#SBATCH --array=0-19%2
#SBATCH --cpus-per-task=12
#SBATCH --mem=53G
#SBATCH --time=12:00:00
#SBATCH --output=logs/feature_audit_%a.log

set -euo pipefail
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

FEATURE_GROUPS=(current lags counts decay recency transitions time sensor_change sensor_baseline sensor_trend)
ALL_PLUS_AUDIT="[$(IFS=,; echo "${FEATURE_GROUPS[*]}"),audit_dropped]"

variant() {   # sets NAME, EXPERIMENT, FEATURES and OVERRIDES for array task $1
    local i=$1
    OVERRIDES=()
    if (( i == 0 )); then
        NAME=full;              EXPERIMENT=all_rows_full;          FEATURES="all 10 history groups"
    elif (( i <= 10 )); then
        local g=${FEATURE_GROUPS[i-1]}
        NAME=no_$g;             EXPERIMENT=all_rows_leave_one_out; FEATURES="all groups without $g"
        OVERRIDES=(--set "params.without=[$g]")
    else case $i in
        11) NAME=keep_noise;    EXPERIMENT=all_rows_add_back;      FEATURES="all 10 groups, noise columns kept by cleaning"
            OVERRIDES=(--set cleaner.drop_noise=false) ;;
        12) NAME=add_audit;     EXPERIMENT=all_rows_add_back;      FEATURES="all 10 groups + audit_dropped"
            OVERRIDES=(--set cleaner.drop_noise=false --set "params.groups=$ALL_PLUS_AUDIT") ;;
        13) NAME=plus_regime;   EXPERIMENT=all_rows_fitted;        FEATURES="all 10 groups + HMM regime probabilities"
            OVERRIDES=(--set "params.fitted=[regime]") ;;
        14) NAME=plus_ngram;    EXPERIMENT=all_rows_fitted;        FEATURES="all 10 groups + out-of-fold 4-gram probabilities"
            OVERRIDES=(--set "params.fitted=[ngram]") ;;
        15) NAME=burn_in_none;  EXPERIMENT=all_rows_cleaning;      FEATURES="all 10 groups, burn-in targets kept"
            OVERRIDES=(--set burn_in=null) ;;
        16) NAME=burn_in_60;    EXPERIMENT=all_rows_cleaning;      FEATURES="all 10 groups, burn-in cut-off 60"
            OVERRIDES=(--set burn_in=60) ;;
        17) NAME=no_spike_handling; EXPERIMENT=all_rows_cleaning;  FEATURES="all 10 groups, sensor spikes kept"
            OVERRIDES=(--set cleaner.spike_z=.inf) ;;
        18) NAME=no_transitions_time; EXPERIMENT=all_rows_joint_drop; FEATURES="all groups without transitions and time"
            OVERRIDES=(--set "params.without=[transitions,time]") ;;
        19) NAME=no_sensors;    EXPERIMENT=all_rows_joint_drop;    FEATURES="all groups without the three sensor-history groups"
            OVERRIDES=(--set "params.without=[sensor_change,sensor_baseline,sensor_trend]") ;;
    esac
    fi
}

variant "$SLURM_ARRAY_TASK_ID"
echo "task $SLURM_ARRAY_TASK_ID: $NAME on $(hostname), $SLURM_CPUS_PER_TASK cpus"
.venv/bin/python -m eventflow.train --config configs/hgb_full_all_rows.yaml --name "audit_$NAME" \
    --set "experiment=features/$EXPERIMENT" --set "features=$FEATURES" "${OVERRIDES[@]}"
