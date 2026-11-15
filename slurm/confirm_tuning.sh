#!/bin/bash
# Stage 3 confirmation (DECISIONS.md D16): re-score the tuned settings with train.py, against the
# Stage 2 settings, on the tuning folds and on folds drawn with a fresh seed. The search picked its
# winner on the tuning folds, so only the fresh folds show whether the gain is real.
#
#   .venv/bin/python -m eventflow.tune --config configs/hgb_stage2.yaml --report   (writes the best settings)
#   sbatch slurm/confirm_tuning.sh
#
#SBATCH --job-name=confirm-tuning
#SBATCH --partition=ws-ia
#SBATCH --array=0-3%2
#SBATCH --cpus-per-task=12
#SBATCH --mem=53G
#SBATCH --time=06:00:00
#SBATCH --output=logs/confirm_tuning_%a.log

set -euo pipefail
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

FRESH_SEED=2026
TUNED="params.hgb=$(cat results/tuning/hgb_stage2_best.json)"

case $SLURM_ARRAY_TASK_ID in
    0) NAME=stage3_default;           OVERRIDES=() ;;
    1) NAME=stage3_tuned;             OVERRIDES=(--set "$TUNED") ;;
    2) NAME=stage3_default_fresh;     OVERRIDES=(--set fold_seed=$FRESH_SEED) ;;
    3) NAME=stage3_tuned_fresh;       OVERRIDES=(--set fold_seed=$FRESH_SEED --set "$TUNED") ;;
esac

echo "task $SLURM_ARRAY_TASK_ID: $NAME on $(hostname), $SLURM_CPUS_PER_TASK cpus"
.venv/bin/python -m eventflow.train --config configs/hgb_stage2.yaml --name "$NAME" \
    --set experiment=tuning/confirm --set "features=eight history groups, $NAME" \
    --set "notes=Stage 3 confirmation of the tuned settings (slurm/confirm_tuning.sh)" "${OVERRIDES[@]}"
