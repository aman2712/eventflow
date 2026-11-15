#!/bin/bash
# Stage 3 search (DECISIONS.md D16): two Optuna workers share one study in results/tuning/,
# tuning the five gradient-boosting settings (tune.STAGE2_SETTINGS) for configs/hgb_stage2.yaml. Each worker builds the features once,
# then refits the model per trial; the search stops at 60 finished trials across both workers.
#
#   sbatch slurm/tune_hgb.sh                       (from the repo root, with .venv set up)
#   .venv/bin/python -m eventflow.tune --config configs/hgb_stage2.yaml --report      (afterwards)
#
# The lab's ws-ia QOS allows 2 running jobs, 24 cores and 110 GB per user, hence 2 workers x 12 cores x 53 GB.
#
#SBATCH --job-name=tune-hgb
#SBATCH --partition=ws-ia
#SBATCH --array=0-1
#SBATCH --cpus-per-task=12
#SBATCH --mem=53G
#SBATCH --time=24:00:00
#SBATCH --output=logs/tune_hgb_%a.log

set -euo pipefail
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

echo "worker $SLURM_ARRAY_TASK_ID on $(hostname), $SLURM_CPUS_PER_TASK cpus"
.venv/bin/python -m eventflow.tune --config configs/hgb_stage2.yaml \
    --worker "$SLURM_ARRAY_TASK_ID" --trials 60 --hours 22 "$@"
